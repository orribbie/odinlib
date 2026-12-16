// A stand-in for Manifold's Odin SDK, used by tests/test_bridge_mock.py to run
// the real bridge without a device. Environment variables set its behaviour:
//   MOCK_NO_ATTACH       no device ever attaches
//   MOCK_STATE           state the device reports when it attaches (default 1)
//   MOCK_OPEN_SLEEP_S    how long lidar_open_device() takes
//   MOCK_OPEN_RC         what lidar_open_device() returns
//   MOCK_DEPTH_RC        what lidar_set_depth_parameter() returns
//   MOCK_MAP_RC          what lidar_set_relocalization_map() returns
//   MOCK_START_RC        what lidar_start_stream() returns
//   MOCK_START_SLEEP_S   how long it takes
//   MOCK_STOP_SLEEP_S    how long lidar_stop_stream() takes
//   MOCK_DETACH_AFTER_S  the device is unplugged this long after it started streaming
//   MOCK_LOG             file that records every call, one per line
#include "lidar_api.h"
#include "lidar_api_type.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {
lidar_device_callback_t device_cb = nullptr;
lidar_data_callback_info_t data_cb{};
std::atomic<int> streaming{0};               // number of the running stream, 0 if none

double number(const char* name, double fallback = 0.0) {
    const char* text = std::getenv(name);
    return text ? std::atof(text) : fallback;
}

void sleep_for(double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); }

void record(const char* call) {
    if (const char* path = std::getenv("MOCK_LOG")) {
        if (FILE* file = std::fopen(path, "a")) {
            std::fprintf(file, "%s\n", call);
            std::fclose(file);
        }
    }
}

lidar_device_info_t device_info() {
    lidar_device_info_t info{};
    std::memcpy(info.serial, "MOCK-01", 7);
    std::memcpy(info.model, "mock", 4);
    info.online = true;
    info.initial_state = static_cast<decltype(info.initial_state)>(static_cast<int>(number("MOCK_STATE", 1)));
    return info;
}

void emit() {
    // Four IMU samples per call, 2.5 ms apart (400 Hz), with the device's counter.
    static imu_convert_data_t imu{};
    lidar_data_t sample{};
    sample.type = LIDAR_DT_RAW_IMU;
    sample.stream.imageCount = 1;
    sample.stream.imageList[0].pAddr = &imu;
    sample.stream.imageList[0].length = sizeof(imu);
    for (int i = 0; i < 4; ++i) {
        imu.sequence += 1;
        imu.stamp += 2500000;
        imu.accel_z = 9.81f;
        imu.gyro_x = 0.001f * static_cast<float>(imu.sequence % 1000);
        data_cb.data_callback(&sample, data_cb.user_data);
    }

    static ros_odom_convert_complete_t odom{};
    odom.timestamp_ns += 10000000;
    odom.pos[0] = 1500000;                    // micrometres: 1.5 m
    odom.orient[3] = 1000000;                 // identity quaternion
    static int32_t points[2][7] = {{10000, 20000, 30000, 1, 2, 3, 255}, {-10000, 0, 5000, 250, 128, 7, 255}};
    lidar_data_t data{};
    data.stream.imageCount = 1;
    data.type = LIDAR_DT_SLAM_ODOMETRY;
    data.stream.imageList[0].pAddr = &odom;
    data.stream.imageList[0].length = sizeof(odom);
    data_cb.data_callback(&data, data_cb.user_data);
    data.type = LIDAR_DT_SLAM_CLOUD;
    data.stream.imageList[0].pAddr = points;
    data.stream.imageList[0].length = sizeof(points);
    data_cb.data_callback(&data, data_cb.user_data);
}
}  // namespace

extern "C" {
int lidar_system_init(lidar_device_callback_t callback) {
    record("system_init");
    device_cb = callback;
    if (!std::getenv("MOCK_NO_ATTACH")) {
        std::thread([] {
            sleep_for(0.15);
            lidar_device_info_t info = device_info();
            device_cb(&info, true);
        }).detach();
    }
    return 0;
}
int lidar_system_deinit(void) { record("system_deinit"); return 0; }
int lidar_create_device(lidar_device_info_t*, device_handle* device) {
    record("create");
    *device = reinterpret_cast<device_handle>(1);
    return 0;
}
int lidar_destory_device(device_handle) { record("destroy"); return 0; }
int lidar_register_stream_callback(device_handle, lidar_data_callback_info_t callback) {
    data_cb = callback;
    return 0;
}
int lidar_open_device(device_handle) {
    record("open");
    sleep_for(number("MOCK_OPEN_SLEEP_S"));
    return static_cast<int>(number("MOCK_OPEN_RC"));
}
int lidar_close_device(device_handle) { record("close"); return 0; }
int lidar_set_mode(device_handle, int) { return 0; }
int lidar_set_custom_parameter(device_handle, const char*, const void*, size_t) { return 0; }
int lidar_activate_stream_type(device_handle, int) { return 0; }
int lidar_start_stream(device_handle, int, uint32_t&) {
    record("start_stream");
    sleep_for(number("MOCK_START_SLEEP_S"));
    if (const int rc = static_cast<int>(number("MOCK_START_RC"))) return rc;
    static int number_of_streams = 0;
    const int mine = ++number_of_streams;
    streaming = mine;
    std::thread([mine] {
        const auto begin = std::chrono::steady_clock::now();
        const double detach_after = number("MOCK_DETACH_AFTER_S", -1.0);
        while (streaming == mine) {
            emit();
            sleep_for(0.01);
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - begin;
            if (detach_after >= 0 && elapsed.count() > detach_after) {
                streaming = 0;
                lidar_device_info_t info = device_info();
                device_cb(&info, false);
            }
        }
    }).detach();
    return 0;
}
int lidar_stop_stream(device_handle, int) {
    record("stop_stream");
    streaming = 0;
    sleep_for(number("MOCK_STOP_SLEEP_S"));
    record("stopped");
    return 0;
}
int lidar_get_calib_file(device_handle, const char* directory) {
    if (FILE* file = std::fopen((std::string(directory) + "/calib.yaml").c_str(), "w")) std::fclose(file);
    return 0;                                    // like the real one, whether it could be written or not
}
int lidar_get_calibration(device_handle, lidar_calibration_t*) { return -1; }
int lidar_get_version(device_handle, lidar_fireware_version_t* version) {
    std::memset(version, 0, sizeof(*version));
    version->soc_version = {0, 12, 0};
    return 0;
}
int lidar_set_depth_parameter(device_handle, const lidar_depth_para_t* depth) {
    record(("depth_odr=" + std::to_string(static_cast<int>(depth->odr))).c_str());
    return streaming ? -1 : static_cast<int>(number("MOCK_DEPTH_RC"));
}
int lidar_save_map(device_handle, const char*, const char*, uint32_t) {
    record("save_map");
    sleep_for(1.0);
    record("map_saved");
    return 0;
}
int lidar_set_relocalization_map(device_handle, const char* path) {
    record((std::string("map=") + path).c_str());
    return static_cast<int>(number("MOCK_MAP_RC"));
}
}
