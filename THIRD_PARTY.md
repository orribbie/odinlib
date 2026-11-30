# Third-party software

odinlib contains no code or binaries from Manifold. Its build downloads them.

| What | Author | License | How odinlib uses it |
|---|---|---|---|
| [Odin 1 host SDK](https://github.com/manifoldsdk/odin_ros_driver) (`include/lidar_api.h`, `include/lidar_api_type.h`, `lib/liblydHostApi_{arm,amd}.a`) | Manifold Tech Limited | Apache-2.0 (license of the repository the files are published in) | downloaded at build time from the commits and checksums in `src/odinlib/sdk_manifest.json`, and linked into the bridge modules |
| [pybind11](https://github.com/pybind/pybind11) | Wenzel Jakob and contributors | BSD-3-Clause | build dependency |
| [scikit-build-core](https://github.com/scikit-build/scikit-build-core) | scikit-build contributors | Apache-2.0 | build dependency |
| [NumPy](https://numpy.org) | NumPy developers | BSD-3-Clause | runtime dependency |
| libusb-1.0 | libusb project | LGPL-2.1 | system library, linked dynamically |

The SDK headers carry the notice "Copyright (c) 2025, Manifold Tech Limited, All
Rights Reserved". If you redistribute a build of odinlib (a wheel, a container
image), it contains Manifold's library; check Manifold's terms for your use.
