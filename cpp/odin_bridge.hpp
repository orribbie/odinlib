// odin_bridge.hpp — pybind11 wrapper around Manifold's Odin 1 host SDK (lidar_api.h).
//
// The SDK ships as a static archive with a C ABI. This wraps it so Python can
// use the Odin without ROS.
//
// Design:
//   * SDK data callbacks run on internal SDK threads and only touch C++ buffers
//     (no Python / no GIL) -> they copy the latest frame per type under a
//     mutex. Pointers from the SDK are only valid during the callback, so
//     they are copied immediately (see lidar_api.h "Data Lifetime" note).
//   * Python-facing getters lock the mutex, copy out, unlock, then build numpy
//     arrays (GIL held by the caller). They return None until the first frame.
//   * lidar_system_init()'s device callback has no user_data argument, so the
//     sensor is reached through a single global pointer (g_self): one sensor
//     per process.
//   * A device that is left streaming refuses every new connection until it is
//     power-cycled. Whatever way a session ends, stop_session() therefore lets a
//     connection or call in progress finish, stops the stream and waits for it.
//
// One .cpp per SDK release includes this file (see module.cpp.in).

#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "lidar_api.h"
#include "lidar_api_type.h"

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/types.h>
#include <unistd.h>

namespace py = pybind11;

// Manifold's library keeps global objects (threads, mutexes, condition variables)
// whose destructors misbehave at process exit: one waits forever on a thread of
// its own, another aborts. The operating system cleans up at exit anyway, so the
// destructors are not registered at all. The linker sends the library's (and this
// module's) calls to __cxa_atexit here; the host program and every other library
// keep their own exit handling.
extern "C" int __wrap___cxa_atexit(void (*)(void*), void*, void*) { return 0; }

namespace odinlib {

// ---- forward declarations (callbacks must be passable to the C SDK) ----
// ---------------------------------------------------------------------------
// Copy a std::vector into a freshly-allocated numpy buffer SAFELY.
//
// The getters below size their arrays from the frame's declared dimensions
// (h*w, n*7) but the vectors are sized from the transport length (length/4).
// Those are two independent numbers. When they disagreed, the memcpy ran off
// the end of the numpy allocation and corrupted the heap — observed as
// "free(): corrupted unsorted chunks" inside get_dtof_cloud() on a raw-mode
// stream, and as unattributable aborts much later in long runs.
//
// Copy the overlap, zero the rest, and say so once per getter rather than
// trusting the two numbers to agree.
// ---------------------------------------------------------------------------
template <typename T>
static void copy_bounded(T* dst, size_t cap, const std::vector<T>& src,
                         const char* who) {
    const size_t n = std::min(cap, src.size());
    if (n) std::memcpy(dst, src.data(), n * sizeof(T));
    if (n < cap) std::memset(dst + n, 0, (cap - n) * sizeof(T));
    if (src.size() != cap) {
        static std::atomic<int> warned{0};
        if (warned.fetch_add(1) < 3) {
            fprintf(stderr,
                    "[odinlib] WARNING: %s buffer mismatch: array holds %zu, "
                    "frame carries %zu (copied %zu). Dimensions and transport "
                    "length disagree.\n", who, cap, src.size(), n);
            fflush(stderr);
        }
    }
}


// lidar_fireware_version_t -> {"kernel": (0, 12, 0), "mcu": ..., "soc": ..., "daemon": ..., "slam": ...}
static py::dict versions_to_dict(const lidar_fireware_version_t& v) {
    auto t = [](const lidar_version_t& x) { return py::make_tuple(x.major, x.minor, x.patch); };
    py::dict d;
    d["kernel"] = t(v.kernel_version);
    d["mcu"]    = t(v.mcu_version);
    d["soc"]    = t(v.soc_version);        // "the firmware version" Manifold's driver checks
    d["daemon"] = t(v.Daemon_proc_version);
    d["slam"]   = t(v.slam_version);
    return d;
}

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

class OdinSensor;
static std::atomic<OdinSensor*> g_self{nullptr};

// The SDK is initialised once per process and never shut down again:
//   * lidar_system_deinit() double-frees memory when no device ever connected
//     (SDK 0.12.0, intermittently), and
//   * it does not reset the SDK: lidar_system_init() after it answers "SDK
//     already initialized".
// A session therefore only opens and closes the device. The SDK keeps its
// threads until the process ends (its exit-time destructors are not run, see
// __wrap___cxa_atexit).
static std::atomic<bool> g_sdk_initialized{false};
static std::atomic<pid_t> g_sdk_pid{0};              // the process that did it

// The device that attached last, as reported by the SDK. The attach callback
// only fires when a device is plugged in, not at the start of a session, so a
// later start() connects to this device directly.
static std::mutex g_attached_mtx;
static lidar_device_info_t g_attached_info{};
static std::atomic<bool> g_attached{false};

// A session could not be ended properly (the device did not answer, or Ctrl-C was
// pressed twice). The SDK may be stuck in it, so this process starts no other one.
static std::atomic<bool> g_stop_failed{false};
static void device_cb_free(const lidar_device_info_t* info, bool attach);
static void data_cb_free(const lidar_data_t* data, void* user);

// ---- latest-frame buffers ----
struct RgbFrame {
    uint64_t ts = 0;
    uint32_t w = 0, h = 0;
    bool is_jpeg = false;             // false => NV12 (length == w*h*3/2)
    std::vector<uint8_t> data;
    bool valid = false;
};
struct CloudFrame {
    uint64_t ts = 0;
    uint32_t n = 0;
    std::vector<int32_t> data;        // n * 7 int32 (xyz + rgba), see slam_cloud_point_t
    bool valid = false;
};
struct DepthFrame {
    uint64_t ts = 0;
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> raw;         // bytes as sent, 4 (or 2) per pixel: see depth_to_metres()
    bool valid = false;
};
struct DtofCloudFrame {               // organized dToF cloud (camera frame, 256x192)
    uint64_t ts = 0;
    uint32_t w = 0, h = 0;
    std::vector<float> xyz;           // h*w*3 interleaved, in the units the device sent
    float scale = 1.0f;               // factor to metres
    bool valid = false;
};

// The SDK documents the dToF depth image as float metres. Firmware 0.12.0
// sends whole millimetres in 32-bit integers instead (verified on a device:
// the depth equals the cloud's z exactly, in millimetres). Both are accepted.
// Telling them apart is safe: a real depth in metres is far above 1e-6, while
// a millimetre count read as a float is a denormal below 1e-38.
static bool sent_as_float_metres(const uint8_t* bytes, size_t length) {
    for (size_t i = 0; i + 4 <= length; i += 4) {
        float v;
        std::memcpy(&v, bytes + i, 4);
        if (std::isfinite(v) && std::fabs(v) > 1e-6f) return true;
    }
    return false;
}

static void depth_to_metres(const std::vector<uint8_t>& raw, size_t pixels, float* out) {
    std::fill(out, out + pixels, 0.0f);
    if (raw.size() == pixels * 2) {                        // uint16 millimetres
        for (size_t i = 0; i < pixels; ++i) {
            uint16_t v;
            std::memcpy(&v, raw.data() + i * 2, 2);
            out[i] = v * 1e-3f;
        }
        return;
    }
    const size_t n = std::min(pixels, raw.size() / 4);
    if (sent_as_float_metres(raw.data(), raw.size())) {
        std::memcpy(out, raw.data(), n * 4);
        return;
    }
    for (size_t i = 0; i < n; ++i) {                       // uint32 millimetres
        uint32_t v;
        std::memcpy(&v, raw.data() + i * 4, 4);
        out[i] = v * 1e-3f;
    }
}
struct OdomFrame {
    uint64_t ts = 0;
    double pos[3]  = {0, 0, 0};       // meters
    double quat[4] = {0, 0, 0, 1};    // x, y, z, w
    double lin[3]  = {0, 0, 0};
    double ang[3]  = {0, 0, 0};
    bool valid = false;
};
struct ImuFrame {
    uint64_t ts = 0;
    float accel[3] = {0, 0, 0};       // m/s^2
    float gyro[3]  = {0, 0, 0};       // rad/s
    bool valid = false;
};
// One IMU sample as the device sent it, and when it arrived here.
struct ImuSample {
    uint64_t stamp = 0;               // ns, the device's clock
    uint64_t sequence = 0;            // the device's counter
    double host_time = 0.0;           // s since 1970, this computer's clock
    float accel[3] = {0, 0, 0};       // m/s^2
    float gyro[3]  = {0, 0, 0};       // rad/s
};

class OdinSensor {
public:
    OdinSensor() = default;

    // Deleter for the Python object. The SDK's threads may still call into a sensor
    // after its session ended (a stop that ran out of time, a connection still being
    // set up), so a sensor that was started is kept, without its frames.
    struct StopAndKeep {
        void operator()(OdinSensor* sensor) const {
            sensor->stop_session(false);
            if (sensor->owner_pid_ == 0) delete sensor;
            else if (sensor->owner_pid_ == getpid()) sensor->free_frames();      // not in a forked child
        }
    };

    // Connect and start the streams of `mode` ("slam" or "raw"). Waits, with the GIL
    // released, until that is done or wait_s is over; a Ctrl-C ends the wait.
    // Calling it again while it has not connected yet continues waiting.
    // depth_odr (-1: leave it) and relocalization_map ("": none) are applied while
    // connecting, the SDK refuses them once the device streams.
    bool start(const std::string& mode, double wait_s, int map_mode, int depth_odr,
               const std::string& relocalization_map) {
        if (mode != "slam" && mode != "raw") {
            throw py::value_error("mode must be \"slam\" or \"raw\", not \"" + mode + "\"");
        }
        if (!running_) {
            wait_for_previous_session();
            slam_mode_ = (mode == "slam");
            map_mode_ = map_mode;
            depth_odr_ = depth_odr;
            relocalization_map_ = relocalization_map;
            if (!open_session()) return false;
        }
        const auto deadline = Clock::now() + Seconds(wait_s);
        while (!connected_ && keep_running_ && Clock::now() < deadline) {
            {
                py::gil_scoped_release rel;          // connecting happens on an SDK thread
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (PyErr_CheckSignals() != 0) throw py::error_already_set();
        }
        return connected_;
    }

    // Stop the streams, release the device and wait until that is done.
    void stop() { stop_session(true); }

    bool connected() const { return connected_; }

    // Why the device is not connected: (stage, SDK error code). The stage is "" if
    // none has attached, "streaming" or "detached", or the step that failed.
    py::tuple problem() {
        std::lock_guard<std::mutex> lk(problem_mtx_);
        return py::make_tuple(problem_stage_, problem_code_);
    }

    py::dict counts() const {
        py::dict d;
        d["rgb"]   = rgb_count_.load();
        d["cloud"] = cloud_count_.load();
        d["odom"]  = odom_count_.load();
        d["depth"] = depth_count_.load();
        d["imu"]   = imu_count_.load();
        d["odom_hf"] = odom_hf_count_.load();
        return d;
    }

    // ---------- called from SDK threads (C++ only, no Python) ----------
    void on_device(const lidar_device_info_t* info, bool attach) {
        if (!attach) {
            if (connected_) { detached_ = true; set_problem("detached"); }
            connected_ = false;
        } else if (info) {
            connect_device(*info);
        }
    }

    // Open the attached device and start its streams. Called by the attach callback,
    // or by start() for a device that was attached already.
    void connect_device(const lidar_device_info_t& info) {
        // Not waiting for the lock: whoever holds it is connecting or stopping already.
        std::unique_lock<std::mutex> lk(device_mtx_, std::try_to_lock);
        if (!lk || dev_ || !keep_running_) return;
        if (info.initial_state == LIDAR_DEVICE_STREAMING) {
            set_problem("streaming");        // in use, or left streaming by a killed program
            return;
        }

        device_handle dev = nullptr;
        int rc = lidar_create_device(const_cast<lidar_device_info_t*>(&info), &dev);
        if (rc != 0) { set_problem("create", rc); return; }

        lidar_data_callback_info_t cb{};
        cb.data_callback = &data_cb_free;
        cb.user_data     = this;
        rc = lidar_register_stream_callback(dev, cb);
        if (rc == 0) rc = lidar_open_device(dev);
        if (rc != 0) {
            lidar_destory_device(dev);
            set_problem("open", rc);
            return;
        }

        const auto give_up = [&](const char* step, int code) {
            lidar_close_device(dev);
            lidar_destory_device(dev);
            set_problem(step, code);
        };

        if (depth_odr_ >= 0) {
            lidar_depth_para_t depth{};
            depth.odr = static_cast<lidar_depth_odr_e>(depth_odr_);
            rc = lidar_set_depth_parameter(dev, &depth);
            if (rc != 0) return give_up("depth_odr", rc);
        }

        const int mode = slam_mode_ ? LIDAR_MODE_SLAM : LIDAR_MODE_RAW;
        lidar_set_mode(dev, mode);

        if (slam_mode_) {
            // custom_map_mode: 0=odometry (no loop closure, drifts),
            // 1=mapping (loop closure + saveable map), 2=relocalization.
            // Default 1 so the cloud is properly registered into a clean map.
            int mm = map_mode_;
            lidar_set_custom_parameter(dev, "custom_map_mode", &mm, sizeof(int));
            if (!relocalization_map_.empty()) {
                for (int attempt = 0; attempt < 3; ++attempt) {      // as often as Manifold's driver
                    rc = lidar_set_relocalization_map(dev, relocalization_map_.c_str());
                    if (rc == 0) break;
                }
                if (rc != 0) return give_up("relocalization_map", rc);
            }
        }

        lidar_activate_stream_type(dev, LIDAR_DT_RAW_RGB);
        lidar_activate_stream_type(dev, LIDAR_DT_RAW_IMU);
        lidar_activate_stream_type(dev, LIDAR_DT_RAW_DTOF);
        if (slam_mode_) {
            lidar_activate_stream_type(dev, LIDAR_DT_SLAM_CLOUD);
            lidar_activate_stream_type(dev, LIDAR_DT_SLAM_ODOMETRY);
            // Odometry at the IMU rate. Harmless if the firmware does not
            // provide it: get_odom_hf() simply stays None.
            lidar_activate_stream_type(dev, LIDAR_DT_SLAM_ODOMETRY_HIGHFREQ);
        }

        // Start the stream set of this mode. In SLAM mode that is RGB, SLAM cloud,
        // odometry and IMU. Raw DTOF does not stream alongside (verified on firmware
        // 0.12.0: starting it explicitly stalls the SLAM cloud and odometry), so
        // get_depth() and get_dtof_cloud() stay empty in SLAM mode.
        rc = keep_running_ ? 0 : -1;                 // stop() was called meanwhile
        if (rc == 0) {
            uint32_t odr = 0;
            rc = lidar_start_stream(dev, mode, odr);
        }
        if (rc != 0) return give_up("start", rc);
        dev_ = dev;
        connected_at_ = Clock::now();
        set_problem("");
        connected_ = true;
        // Calibration is not fetched here: until the device streams,
        // lidar_get_calibration() returns zeros. get_calibration() asks for it when
        // called, and keeps it once the device returns real intrinsics.
    }

    void on_data(const lidar_data_t* data) {
        if (!data || data->stream.imageCount < 1) return;
        const buffer_List_t& im = data->stream.imageList[0];
        if (!im.pAddr || im.length == 0) return;

        switch (data->type) {
        case LIDAR_DT_RAW_RGB: {
            std::lock_guard<std::mutex> lk(mtx_);
            rgb_.ts = im.timestamp;
            rgb_.w = im.width;
            rgb_.h = im.height;
            // NV12 iff length matches the planar YUV size, else JPEG (host_sdk_sample.h:806)
            rgb_.is_jpeg = (im.length != (uint64_t)im.width * im.height * 3 / 2);
            rgb_.data.assign((const uint8_t*)im.pAddr, (const uint8_t*)im.pAddr + im.length);
            rgb_.valid = true;
            rgb_count_++;
            break;
        }
        case LIDAR_DT_SLAM_CLOUD: {
            uint32_t n = im.length / (7 * sizeof(int32_t));  // slam_cloud_point_t = 28 bytes
            std::lock_guard<std::mutex> lk(mtx_);
            cloud_.ts = im.timestamp;
            cloud_.n = n;
            cloud_.data.resize((size_t)n * 7);
            std::memcpy(cloud_.data.data(), im.pAddr, (size_t)n * 7 * sizeof(int32_t));
            cloud_.valid = true;
            cloud_count_++;
            break;
        }
        case LIDAR_DT_SLAM_ODOMETRY_HIGHFREQ: {
            // Same payload as LIDAR_DT_SLAM_ODOMETRY, published at the IMU
            // rate instead of the dToF rate. The SLAM odometry stream this
            // stack used until now delivers ~10 Hz (measured on the wire),
            // which is one new pose per three control ticks at control_hz=30
            // and far too coarse to damp a plant with ~400 ms of steering lag.
            if (im.length < sizeof(ros_odom_convert_complete_t)) break;
            const auto* o = (const ros_odom_convert_complete_t*)im.pAddr;
            std::lock_guard<std::mutex> lk(mtx_);
            odom_hf_.ts = o->timestamp_ns;
            for (int i = 0; i < 3; ++i) odom_hf_.pos[i] = o->pos[i] / 1.0e6;
            for (int i = 0; i < 4; ++i) odom_hf_.quat[i] = o->orient[i] / 1.0e6;
            for (int i = 0; i < 3; ++i) odom_hf_.lin[i] = o->linear_velocity[i] / 1.0e6;
            for (int i = 0; i < 3; ++i) odom_hf_.ang[i] = o->angular_velocity[i] / 1.0e6;
            odom_hf_.valid = true;
            odom_hf_count_++;
            break;
        }
        case LIDAR_DT_SLAM_ODOMETRY: {
            if (im.length < sizeof(ros_odom_convert_complete_t)) break;
            const auto* o = (const ros_odom_convert_complete_t*)im.pAddr;
            std::lock_guard<std::mutex> lk(mtx_);
            odom_.ts = o->timestamp_ns;
            for (int i = 0; i < 3; ++i) odom_.pos[i] = o->pos[i] / 1.0e6;          // um -> m
            for (int i = 0; i < 4; ++i) odom_.quat[i] = o->orient[i] / 1.0e6;       // x,y,z,w
            for (int i = 0; i < 3; ++i) odom_.lin[i] = o->linear_velocity[i] / 1.0e6;
            for (int i = 0; i < 3; ++i) odom_.ang[i] = o->angular_velocity[i] / 1.0e6;
            odom_.valid = true;
            odom_count_++;
            break;
        }
        case LIDAR_DT_RAW_DTOF: {
            // imageCount==4: [0] depth, [1] organized xyz, [2] and [3] confidence/intensity.
            // [2] and [3] arrive as 4 bytes per pixel in an undocumented packing that does
            // not match Manifold's documentation, so they are not decoded.
            const auto& s = data->stream;
            std::lock_guard<std::mutex> lk(mtx_);
            // depth image (256x192)
            bool millimetres = false;
            const buffer_List_t& d = s.imageList[0];
            if (d.pAddr && d.length) {
                depth_.ts = d.timestamp; depth_.w = d.width; depth_.h = d.height;
                depth_.raw.assign((const uint8_t*)d.pAddr, (const uint8_t*)d.pAddr + d.length);
                depth_.valid = true;
                const size_t pixels = (size_t)d.width * d.height;
                millimetres = depth_.raw.size() == pixels * 2 ||
                              !sent_as_float_metres(depth_.raw.data(), depth_.raw.size());
            }
            // organized XYZ point cloud (camera frame), in the same unit as the depth image
            if (s.imageCount >= 2) {
                const buffer_List_t& p = s.imageList[1];
                if (p.pAddr && p.length) {
                    uint32_t n = p.length / sizeof(float);
                    dtof_.ts = p.timestamp; dtof_.w = p.width; dtof_.h = p.height;
                    dtof_.xyz.resize(n);
                    std::memcpy(dtof_.xyz.data(), p.pAddr, (size_t)n * sizeof(float));
                    dtof_.scale = millimetres ? 1e-3f : 1.0f;
                    dtof_.valid = true;
                }
            }
            depth_count_++;
            break;
        }
        case LIDAR_DT_RAW_IMU: {
            if (im.length < sizeof(imu_convert_data_t)) break;
            const auto* u = (const imu_convert_data_t*)im.pAddr;
            std::lock_guard<std::mutex> lk(mtx_);
            imu_.ts = u->stamp;
            imu_.accel[0] = u->accel_x; imu_.accel[1] = u->accel_y; imu_.accel[2] = u->accel_z;
            imu_.gyro[0]  = u->gyro_x;  imu_.gyro[1]  = u->gyro_y;  imu_.gyro[2]  = u->gyro_z;
            imu_.valid = true;
            imu_count_++;
            // Every sample is also kept for take_imu(): polling get_imu() misses some.
            ImuSample sample;
            sample.stamp = u->stamp;
            sample.sequence = u->sequence;
            sample.host_time = std::chrono::duration<double>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            std::copy(imu_.accel, imu_.accel + 3, sample.accel);
            std::copy(imu_.gyro, imu_.gyro + 3, sample.gyro);
            if (imu_samples_.size() >= imu_capacity_) {
                // Nobody took them in time: let the oldest tenth go.
                const size_t drop = std::max<size_t>(1, imu_capacity_ / 10);
                imu_samples_.erase(imu_samples_.begin(), imu_samples_.begin() + drop);
                imu_dropped_ += drop;
            }
            imu_samples_.push_back(sample);
            break;
        }
        default:
            break;
        }
    }

    // ---------- Python-facing getters (GIL held by caller) ----------
    py::object get_rgb() {
        RgbFrame f;
        { std::lock_guard<std::mutex> lk(mtx_); if (!rgb_.valid) return py::none(); f = rgb_; }
        py::dict d;
        d["timestamp"] = f.ts;
        d["width"] = f.w;
        d["height"] = f.h;
        d["is_jpeg"] = f.is_jpeg;
        d["data"] = py::array_t<uint8_t>((py::ssize_t)f.data.size(), f.data.data());
        return d;
    }

    py::object get_cloud() {
        CloudFrame f;
        { std::lock_guard<std::mutex> lk(mtx_); if (!cloud_.valid) return py::none(); f = cloud_; }
        auto arr = py::array_t<int32_t>({(py::ssize_t)f.n, (py::ssize_t)7});
        copy_bounded(arr.mutable_data(), (size_t)f.n * 7, f.data, "get_cloud");
        py::dict d;
        d["timestamp"] = f.ts;
        d["n"] = f.n;
        d["xyzrgba"] = arr;   // (n,7) int32: xyz in 0.1mm, rgba in low bytes
        return d;
    }

    py::object get_odom() {
        OdomFrame f;
        { std::lock_guard<std::mutex> lk(mtx_); if (!odom_.valid) return py::none(); f = odom_; }
        py::dict d;
        d["timestamp_ns"] = f.ts;
        d["pos"]      = py::array_t<double>(3, f.pos);    // meters (x,y,z)
        d["quat_xyzw"] = py::array_t<double>(4, f.quat);
        d["lin_vel"]  = py::array_t<double>(3, f.lin);
        d["ang_vel"]  = py::array_t<double>(3, f.ang);
        return d;
    }

    py::object get_odom_hf() {
        OdomFrame f;
        { std::lock_guard<std::mutex> lk(mtx_); if (!odom_hf_.valid) return py::none(); f = odom_hf_; }
        py::dict d;
        d["timestamp_ns"] = f.ts;
        d["pos"]      = py::array_t<double>(3, f.pos);
        d["quat_xyzw"] = py::array_t<double>(4, f.quat);
        d["lin_vel"]  = py::array_t<double>(3, f.lin);
        d["ang_vel"]  = py::array_t<double>(3, f.ang);
        return d;
    }

    // 0 = 10 Hz, 1 = 14.5 Hz, 2 = 29 Hz (lidar_depth_odr_e). The device
    // defaults to 0, which is what this stack has always been running.
    py::object get_depth() {
        DepthFrame f;
        { std::lock_guard<std::mutex> lk(mtx_); if (!depth_.valid) return py::none(); f = depth_; }
        auto arr = py::array_t<float>({(py::ssize_t)f.h, (py::ssize_t)f.w});
        depth_to_metres(f.raw, (size_t)f.h * f.w, arr.mutable_data());
        py::dict d;
        d["timestamp"] = f.ts;
        d["width"] = f.w;
        d["height"] = f.h;
        d["depth"] = arr;
        return d;
    }

    py::object get_dtof_cloud() {
        DtofCloudFrame f;
        { std::lock_guard<std::mutex> lk(mtx_); if (!dtof_.valid) return py::none(); f = dtof_; }
        auto xyz = py::array_t<float>({(py::ssize_t)f.h, (py::ssize_t)f.w, (py::ssize_t)3});
        copy_bounded(xyz.mutable_data(), (size_t)f.h * f.w * 3, f.xyz, "get_dtof_cloud.xyz");
        if (f.scale != 1.0f) {
            float* p = xyz.mutable_data();
            for (size_t i = 0; i < (size_t)f.h * f.w * 3; ++i) p[i] *= f.scale;
        }
        py::dict d;
        d["timestamp"] = f.ts;
        d["width"] = f.w;
        d["height"] = f.h;
        d["xyz"] = xyz;   // (h,w,3) float meters, camera frame
        d["confidence"] = py::none();     // see on_data(): the SDK's layout is not documented
        return d;
    }

    py::object get_imu() {
        ImuFrame f;
        { std::lock_guard<std::mutex> lk(mtx_); if (!imu_.valid) return py::none(); f = imu_; }
        py::dict d;
        d["timestamp"] = f.ts;
        d["accel"] = py::array_t<float>(3, f.accel);
        d["gyro"]  = py::array_t<float>(3, f.gyro);
        return d;
    }

    // Every IMU sample since the last call, in the order they arrived.
    py::dict take_imu() {
        std::vector<ImuSample> samples;
        uint64_t dropped;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            samples.swap(imu_samples_);
            imu_samples_.reserve(std::min<size_t>(imu_capacity_, 2048));
            dropped = imu_dropped_;
            imu_dropped_ = 0;
        }
        const py::ssize_t n = static_cast<py::ssize_t>(samples.size());
        py::array_t<uint64_t> stamp(n), sequence(n);
        py::array_t<double> host_time(n);
        py::array_t<float> accel({n, py::ssize_t(3)}), gyro({n, py::ssize_t(3)});
        auto st = stamp.mutable_unchecked<1>();
        auto sq = sequence.mutable_unchecked<1>();
        auto ht = host_time.mutable_unchecked<1>();
        auto ac = accel.mutable_unchecked<2>();
        auto gy = gyro.mutable_unchecked<2>();
        for (py::ssize_t i = 0; i < n; ++i) {
            const ImuSample& sample = samples[static_cast<size_t>(i)];
            st(i) = sample.stamp;
            sq(i) = sample.sequence;
            ht(i) = sample.host_time;
            for (py::ssize_t axis = 0; axis < 3; ++axis) {
                ac(i, axis) = sample.accel[axis];
                gy(i, axis) = sample.gyro[axis];
            }
        }
        py::dict d;
        d["timestamp"] = stamp;
        d["sequence"] = sequence;
        d["host_time"] = host_time;
        d["accel"] = accel;
        d["gyro"] = gyro;
        d["dropped"] = dropped;
        return d;
    }

    // Is this calibration physically possible, or uninitialised memory?
    //
    // lidar_get_calibration() can return success without writing anything —
    // at startup the device is not streaming yet. The struct used to be an
    // uninitialised local, so what came back was whatever was on the stack.
    // Observed on hardware:
    //
    //     fx=-85990.50  fy=0.00  cx=-187931177224904674115584.00  cy=0.00
    //
    // The old acceptance test was `intrinsics[0] != 0.0f`, written to reject
    // the firmware's all-zero intrinsics. Garbage is non-zero, so it passed —
    // and worse, was cached into calib_valid_, so the bad read persisted for
    // the life of the process and every later call returned it too.
    static bool calib_plausible(const lidar_calibration_t& c) {
        const float fx = c.intrinsics[0], fy = c.intrinsics[4];
        const float cx = c.intrinsics[2], cy = c.intrinsics[5];
        if (!std::isfinite(fx) || !std::isfinite(fy) ||
            !std::isfinite(cx) || !std::isfinite(cy)) return false;
        if (fx < 50.0f || fx > 5000.0f) return false;
        if (fy < 50.0f || fy > 5000.0f) return false;
        if (std::fabs(cx) > 20000.0f || std::fabs(cy) > 20000.0f) return false;
        return true;
    }

    py::object get_calibration() {
        lidar_calibration_t c{};          // zero-initialised: never read stack junk
        bool ok = false;
        { std::lock_guard<std::mutex> lk(mtx_); if (calib_valid_) { c = calib_; ok = true; } }
        if (!ok) {
            lidar_calibration_t probe{};
            const int rc = with_device([&](device_handle dev) { return lidar_get_calibration(dev, &probe); });
            if (rc == 0 && calib_plausible(probe)) {
                c = probe;
                ok = true;
                std::lock_guard<std::mutex> lk(mtx_);
                calib_ = c; calib_valid_ = true;
            }
        }
        // Returning None when the device has nothing real to say is the honest
        // answer; callers already fall back to config values.
        if (!ok) return py::none();
        py::dict d;
        auto K = py::array_t<float>(9);  std::memcpy(K.mutable_data(), c.intrinsics, 9 * sizeof(float));
        auto E = py::array_t<float>(16); std::memcpy(E.mutable_data(), c.extrinsics, 16 * sizeof(float));
        d["intrinsics"] = K;     // 3x3 row-major K
        d["extrinsics"] = E;     // 4x4 row-major (cam <-> imu/lidar)
        d["fx"] = c.intrinsics[0];
        d["fy"] = c.intrinsics[4];
        d["cx"] = c.intrinsics[2];
        d["cy"] = c.intrinsics[5];
        { std::lock_guard<std::mutex> lk(mtx_);
          d["width"]  = rgb_.valid ? rgb_.w : 0u;
          d["height"] = rgb_.valid ? rgb_.h : 0u; }
        return d;
    }

    // Firmware versions reported by the connected Odin, or None.
    py::object get_version() {
        lidar_fireware_version_t v{};
        if (with_device([&](device_handle dev) { return lidar_get_version(dev, &v); }) != 0) return py::none();
        return versions_to_dict(v);
    }

    bool get_calib_file(const std::string& directory) {
        return with_device([&](device_handle dev) { return lidar_get_calib_file(dev, directory.c_str()); }) == 0;
    }
    int set_custom_parameter(const std::string& name, int value) {
        return with_device([&](device_handle dev) {
            return lidar_set_custom_parameter(dev, name.c_str(), &value, sizeof(int));
        });
    }
    int save_map(const std::string& dest_dir, const std::string& file_name, uint32_t timeout_ms) {
        return with_device([&](device_handle dev) {
            return lidar_save_map(dev, dest_dir.c_str(), file_name.c_str(), timeout_ms);
        });
    }

private:
    // Throws when no session can begin now; waits for a stop() in another thread.
    void wait_for_previous_session() {
        if (g_sdk_initialized && g_sdk_pid != getpid()) {
            throw std::runtime_error(
                "a forked process cannot use the Odin that its parent opened: start the process with "
                "multiprocessing's \"spawn\" method");
        }
        OdinSensor* last = g_self;                   // the sensor of the previous session, if any
        if (last && last != this && last->running_) {
            throw std::runtime_error("another OdinSensor is already running in this program");
        }
        if (last && last->release_) last->wait_released(*last->release_, true);
        if (g_stop_failed) {
            throw std::runtime_error(
                "the previous session of this program did not stop properly: power-cycle the Odin and "
                "start a new program (or restart the kernel)");
        }
    }

    // Begin a session: initialise the SDK the first time (the attach callback then
    // connects), or connect to the device that is attached already.
    bool open_session() {
        owner_pid_ = getpid();
        connected_ = false;
        detached_ = false;
        set_problem("");
        forget_frames();
        keep_running_ = true;
        running_ = true;
        g_self = this;
        if (!g_sdk_initialized) {
            int rc;
            { py::gil_scoped_release rel; rc = lidar_system_init(&device_cb_free); }
            if (rc != 0) {
                keep_running_ = false;
                running_ = false;
                set_problem("init", rc);
                return false;
            }
            g_sdk_initialized = true;
            g_sdk_pid = getpid();
        } else if (g_attached) {
            // The attach callback will not fire again for this device.
            lidar_device_info_t info;
            { std::lock_guard<std::mutex> lk(g_attached_mtx); info = g_attached_info; }
            std::thread([this, info] { connect_device(info); }).detach();
        }
        return true;
    }

    // No frame, count or calibration of an earlier session is returned in a new one.
    void forget_frames() {
        std::lock_guard<std::mutex> lk(mtx_);
        rgb_.valid = cloud_.valid = depth_.valid = dtof_.valid = false;
        odom_.valid = odom_hf_.valid = imu_.valid = calib_valid_ = false;
        rgb_count_ = cloud_count_ = odom_count_ = depth_count_ = imu_count_ = odom_hf_count_ = 0;
        imu_samples_.clear();
        imu_dropped_ = 0;
        // 30 s at 400 Hz unless the tests ask for less.
        const char* buffer = std::getenv("ODINLIB_IMU_BUFFER");
        imu_capacity_ = buffer && std::atol(buffer) > 0 ? static_cast<size_t>(std::atol(buffer)) : 12000;
    }

    void free_frames() {
        std::lock_guard<std::mutex> lk(mtx_);
        rgb_ = {};
        cloud_ = {};
        depth_ = {};
        dtof_ = {};
        imu_samples_ = {};
    }

    // End the session: let a connection or device call in progress finish, stop the
    // stream, release the device, and wait for all that. A second call, from another
    // thread or from a signal handler that runs meanwhile, waits for the same thing.
    void stop_session(bool interruptible) {
        if (owner_pid_ != getpid()) {
            // Never started, or a copy in a forked child: the device belongs to the parent.
            running_ = false;
            connected_ = false;
            return;
        }
        keep_running_ = false;
        if (running_.exchange(false)) {
            connected_ = false;
            auto release = std::make_shared<Release>();
            release_ = release;
            // In a thread of its own: these SDK calls can block for good when the
            // device has stopped answering.
            std::thread([this, release] {
                release_device();
                std::lock_guard<std::mutex> lk(release->mtx);
                release->done = true;
                release->cv.notify_all();
            }).detach();
        }
        if (auto release = release_) wait_released(*release, interruptible);
    }

    void release_device() {
        std::lock_guard<std::mutex> lk(device_mtx_);
        connected_ = false;
        if (!dev_) return;
        if (detached_) { dev_ = nullptr; return; }   // unplugged: nothing left to stop
        // A precaution: let the device finish starting up before it is stopped.
        std::this_thread::sleep_until(connected_at_ + settle_time());
        lidar_stop_stream(dev_, slam_mode_ ? LIDAR_MODE_SLAM : LIDAR_MODE_RAW);
        lidar_close_device(dev_);
        lidar_destory_device(dev_);
        dev_ = nullptr;
    }

    // Progress of release_device().
    struct Release {
        std::mutex mtx;
        std::condition_variable cv;
        bool done = false;
    };

    // Wait for a release with the GIL released. A device that is only slow is given
    // plenty of time, since giving up leaves it streaming. For the same reason the
    // first Ctrl-C (or other exception from a signal handler) is raised only once
    // the device has stopped; a second one gives up.
    void wait_released(Release& release, bool interruptible) {
        const Seconds limit = settle_time() + stop_limit();
        const auto deadline = Clock::now() + limit;
        std::unique_ptr<py::error_already_set> interrupt;
        bool done = false;
        while (true) {
            {
                py::gil_scoped_release rel;
                std::unique_lock<std::mutex> lk(release.mtx);
                done = release.cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return release.done; });
            }
            if (done || Clock::now() >= deadline) break;
            if (interruptible && PyErr_CheckSignals() != 0) {
                const bool again = interrupt != nullptr;
                interrupt = std::make_unique<py::error_already_set>();
                if (again) break;
                say("stopping the Odin, this can take some seconds. Press Ctrl-C again to give up waiting "
                    "(the Odin may then need a power cycle).");
            }
        }
        if (!done) {
            g_stop_failed = true;
            say(interrupt ? "WARNING: interrupted while stopping the Odin. If it refuses new connections, power-cycle it."
                          : "WARNING: the Odin did not stop in time. If it refuses new connections, power-cycle it.");
        }
        if (interrupt) throw py::error_already_set(*interrupt);
    }

    static void say(const char* text) {
        fprintf(stderr, "[odinlib] %s\n", text);
        fflush(stderr);
    }

    // Seconds from an environment variable (the tests shorten the waits), or `fallback`.
    static Seconds seconds_from_env(const char* name, double fallback) {
        const char* text = std::getenv(name);
        char* end = nullptr;
        const double value = text ? std::strtod(text, &end) : fallback;
        return Seconds((text && end != text) ? value : fallback);
    }
    static Seconds settle_time() { return seconds_from_env("ODINLIB_SETTLE_S", 5.0); }
    static Seconds stop_limit() { return seconds_from_env("ODINLIB_STOP_LIMIT_S", 60.0); }

    void set_problem(const char* stage, int code = 0) {
        std::lock_guard<std::mutex> lk(problem_mtx_);
        problem_stage_ = stage;
        problem_code_ = code;
    }

    // Run a call on the connected device, with the GIL released; -1 if there is none.
    // Calls take turns, and stop() waits for one in progress.
    template <typename Call>
    int with_device(Call&& call) {
        py::gil_scoped_release rel;
        if (!connected_) return -1;
        std::lock_guard<std::mutex> lk(device_mtx_);
        return (connected_ && dev_) ? call(dev_) : -1;
    }

    // Held while connecting, during calls on the device, and while releasing it.
    std::mutex device_mtx_;
    device_handle dev_ = nullptr;
    Clock::time_point connected_at_{};

    pid_t owner_pid_ = 0;                            // process of the session, 0 if never started
    bool slam_mode_ = true;
    int map_mode_ = 1;
    int depth_odr_ = -1;
    std::string relocalization_map_;
    std::atomic<bool> running_{false};               // between start() and stop()
    std::atomic<bool> keep_running_{true};           // cleared by stop()
    std::atomic<bool> connected_{false};
    std::atomic<bool> detached_{false};              // unplugged while connected
    std::shared_ptr<Release> release_;

    std::mutex problem_mtx_;
    std::string problem_stage_;
    int problem_code_ = 0;

    std::mutex mtx_;
    RgbFrame rgb_;
    CloudFrame cloud_;
    DepthFrame depth_;
    DtofCloudFrame dtof_;
    OdomFrame odom_;
    OdomFrame odom_hf_;
    ImuFrame imu_;
    std::vector<ImuSample> imu_samples_;             // for take_imu()
    size_t imu_capacity_ = 12000;
    uint64_t imu_dropped_ = 0;
    lidar_calibration_t calib_{};
    bool calib_valid_ = false;

    std::atomic<uint64_t> rgb_count_{0}, cloud_count_{0}, odom_count_{0},
                          depth_count_{0}, imu_count_{0}, odom_hf_count_{0};
};

// ---- C-callable trampolines ----
static void device_cb_free(const lidar_device_info_t* info, bool attach) {
    {
        std::lock_guard<std::mutex> lk(g_attached_mtx);
        if (attach && info) g_attached_info = *info;
        g_attached = attach;
    }
    if (OdinSensor* self = g_self) self->on_device(info, attach);
}
static void data_cb_free(const lidar_data_t* data, void* user) {
    if (user) reinterpret_cast<OdinSensor*>(user)->on_data(data);
}


// ---------------------------------------------------------------------------
// Firmware probe: read the firmware versions of the first Odin that attaches,
// without starting any stream. The order follows Manifold's sample: create the
// device handle inside the attach callback and call lidar_get_version() before
// lidar_open_device(). Run it in its own process (see odinlib/_probe.py).
// ---------------------------------------------------------------------------
struct ProbeState {
    std::mutex mtx;
    std::condition_variable cv;
    bool attached = false;
    bool done = false;
    bool streaming = false;
    int create_rc = 0;
    int version_rc = -1;
    uint32_t initial_state = 0;
    std::string serial, model;
    lidar_fireware_version_t version{};
    device_handle dev = nullptr;
};
static std::atomic<ProbeState*> g_probe{nullptr};

static std::string fixed_text(const int8_t* p, size_t max) {
    const char* c = reinterpret_cast<const char*>(p);
    size_t n = 0;
    while (n < max && c[n] != '\0') ++n;
    return std::string(c, n);
}

static void probe_cb(const lidar_device_info_t* info, bool attach) {
    ProbeState* s = g_probe.load();
    if (!s || !attach || !info) return;
    {
        std::lock_guard<std::mutex> lk(s->mtx);
        if (s->attached) return;                 // first device only
        s->attached = true;
        s->initial_state = info->initial_state;
        s->streaming = (info->initial_state == LIDAR_DEVICE_STREAMING);
        s->serial = fixed_text(info->serial, LIDAR_SERIAL_MAX);
        s->model  = fixed_text(info->model, LIDAR_MODEL_MAX);
    }
    device_handle dev = nullptr;
    int crc = -1, vrc = -1;
    lidar_fireware_version_t v{};
    if (!s->streaming) {                          // another program is using it: don't interfere
        crc = lidar_create_device(const_cast<lidar_device_info_t*>(info), &dev);
        if (crc == 0) vrc = lidar_get_version(dev, &v);
    }
    {
        std::lock_guard<std::mutex> lk(s->mtx);
        s->create_rc = s->streaming ? 0 : crc;
        s->version_rc = vrc;
        s->version = v;
        s->dev = (crc == 0) ? dev : nullptr;
        s->done = true;
    }
    s->cv.notify_all();
}

// Returns {"ok": bool, "stage": str, "code": int, ...}. stage tells what
// happened: init, attach, busy, create, version, ok, process.
static py::dict probe_firmware(double timeout_s) {
    py::dict d;
    d["ok"] = false;
    if (g_probe || g_sdk_initialized) { d["stage"] = "process"; d["code"] = -1; return d; }

    // Heap-allocated and left alive if the probe times out: an SDK thread may
    // still be writing to it. The process is expected to exit right after
    // (see odinlib/_probe.py), so nothing is torn down under that thread.
    auto* st = new ProbeState();
    g_probe = st;
    int rc;
    bool attached = false, done = false;
    {
        py::gil_scoped_release rel;
        rc = lidar_system_init(&probe_cb);
        if (rc == 0) {
            std::unique_lock<std::mutex> lk(st->mtx);
            st->cv.wait_for(lk, std::chrono::duration<double>(timeout_s),
                            [&] { return st->done; });
            attached = st->attached;
            done = st->done;
            if (done) {
                device_handle dev = st->dev;
                lk.unlock();
                // Release the handle only. lidar_system_deinit() is skipped: it can
                // crash, and the process ends right after this call (_probe.py).
                if (dev) lidar_destory_device(dev);
            }
        }
    }
    g_probe = nullptr;
    bool streaming; int create_rc, version_rc; uint32_t state;
    lidar_fireware_version_t v; std::string serial, model;
    {
        std::lock_guard<std::mutex> lk(st->mtx);
        streaming = st->streaming;
        create_rc = st->create_rc;
        version_rc = st->version_rc;
        state = st->initial_state;
        v = st->version;
        serial = st->serial;
        model = st->model;
    }
    if (done || rc != 0) delete st;        // otherwise leaked on purpose, see above
    d["serial"] = serial;
    d["model"] = model;
    if (rc != 0) { d["stage"] = "init"; d["code"] = rc; return d; }
    if (!done) {
        d["stage"] = attached ? "version" : "attach";
        d["code"] = -2;
        return d;
    }
    d["state"] = state;
    if (streaming)        { d["stage"] = "busy";    d["code"] = 0;          return d; }
    if (create_rc != 0)   { d["stage"] = "create";  d["code"] = create_rc;  return d; }
    if (version_rc != 0)  { d["stage"] = "version"; d["code"] = version_rc; return d; }
    d["ok"] = true;
    d["stage"] = "ok";
    d["code"] = 0;
    d["versions"] = versions_to_dict(v);
    return d;
}

// Everything this extension exposes. Each SDK release is compiled into its own
// extension module (see module.cpp.in); module_local() keeps their types apart
// so several can be loaded in one process.
inline void bind(py::module_& m, const char* sdk_id) {
    m.doc() = "Bridge to the Manifold Odin 1 host SDK";
    m.attr("SDK_ID") = sdk_id;
    m.def("probe_firmware", &probe_firmware, py::arg("timeout_s") = 8.0,
          "Read the firmware versions of the attached Odin without streaming. "
          "Runs the SDK in this process: call it from a separate process.");
    py::class_<OdinSensor, std::unique_ptr<OdinSensor, OdinSensor::StopAndKeep>>(m, "OdinSensor", py::module_local())
        .def(py::init<>())
        .def("start", &OdinSensor::start, py::arg("mode") = "slam", py::arg("wait_s") = 10.0,
             py::arg("map_mode") = 1, py::arg("depth_odr") = -1, py::arg("relocalization_map") = "",
             "Connect and start the streams; wait until connected or timeout. "
             "map_mode: 0=odometry, 1=mapping+loop-closure (default), 2=relocalization.")
        .def("stop", &OdinSensor::stop)
        .def("connected", &OdinSensor::connected)
        .def("problem", &OdinSensor::problem, "Why it is not connected: (stage, SDK error code)")
        .def("counts", &OdinSensor::counts)
        .def("get_rgb", &OdinSensor::get_rgb, "Latest RGB: {timestamp,width,height,is_jpeg,data} or None")
        .def("get_cloud", &OdinSensor::get_cloud, "Latest SLAM cloud: {timestamp,n,xyzrgba(n,7 int32)} or None")
        .def("get_odom", &OdinSensor::get_odom, "Latest odometry: {timestamp_ns,pos(m),quat_xyzw,...} or None")
        .def("get_depth", &OdinSensor::get_depth, "Latest dToF depth (m) or None")
        .def("get_dtof_cloud", &OdinSensor::get_dtof_cloud,
             "Latest organized dToF cloud {timestamp,width,height,xyz(h,w,3) metres,confidence=None} or None")
        .def("get_imu", &OdinSensor::get_imu, "Latest IMU or None")
        .def("take_imu", &OdinSensor::take_imu,
             "Every IMU sample since the last call: timestamp, sequence, host_time, accel, gyro, dropped")
        .def("get_odom_hf", &OdinSensor::get_odom_hf,
             "Latest HIGH-FREQUENCY odometry (IMU rate) or None. Same fields "
             "as get_odom(). None if the firmware does not publish it.")
        .def("get_calibration", &OdinSensor::get_calibration, "Intrinsics K + extrinsics, or None")
        .def("get_calib_file", &OdinSensor::get_calib_file, py::arg("directory"),
             "Save the device's calib.yaml in an existing directory")
        .def("set_custom_parameter", &OdinSensor::set_custom_parameter,
             py::arg("name"), py::arg("value"),
             "Set an int device parameter (e.g. custom_map_mode).")
        .def("save_map", &OdinSensor::save_map,
             py::arg("dest_dir"), py::arg("file_name"), py::arg("timeout_ms") = 0)
        .def("get_version", &OdinSensor::get_version,
             "Firmware versions of the connected Odin {kernel,mcu,soc,daemon,slam} or None.");
}

}  // namespace odinlib
