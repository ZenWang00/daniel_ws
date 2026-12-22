# Native controller regressions

`test_ruckig_policy.cpp` links the real Ruckig library and calls the same
`update_ruckig` step as the controller. Its checks remain active in Release
builds (`NDEBUG` does not disable them). Run with the package's normal CMake/CTest
tests, or without ROS from the repository root:

```bash
daniel_audit="$(mktemp -d)"
git clone --depth 1 --branch v0.9.2 https://github.com/pantor/ruckig.git "$daniel_audit/ruckig"
test "$(git -C "$daniel_audit/ruckig" rev-parse HEAD)" = 7de6b1035e1cad509251b31b3287d10fbcda6baf
cmake -S "$daniel_audit/ruckig" -B "$daniel_audit/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF -DBUILD_PYTHON_MODULE=OFF -DBUILD_CLOUD_CLIENT=OFF
cmake --build "$daniel_audit/build" -j 4
c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -I/usr/include/eigen3 -I"$daniel_audit/ruckig/include" franka_stream/franka_stream/test/test_ruckig_policy.cpp "$daniel_audit/build/libruckig.a" -lpthread -o "$daniel_audit/test_ruckig_policy"
"$daniel_audit/test_ruckig_policy"
```

This requires CMake, a C++17 compiler and Eigen headers. It does not connect to a
robot or run the ROS controller plugin.

The near-stationary input comes from [upstream issue
160](https://github.com/pantor/ruckig/issues/160), with the controller's existing
limits, plus a translated input within its Cartesian workspace. Continuous Time
synchronization returns `-111` for these valid inputs; Discrete succeeds. The
opposite also happens: `test_station_failure` holds the exact input recorded on
M70q in session `ie5ulf80` (2026-12-22), where Discrete returns `-111` because one
axis needs 3.99999997 ms and is asked for exactly four samples.

The production step therefore calculates with Continuous and, only after a
numerical failure, repeats the same step with Discrete. Targets, Time
synchronization and the limits are identical in both. It does not snap positions
or derivatives; when both fail, or the input is invalid, the controller stops.

`test_turn_then_hold` replays the sequence that stopped the station: targets that
turn or move, then stay fixed while the reference settles. The number of stops is
the optional argument (default 1000; about 4 ms each).

Results on 2026-12-22 with Ruckig 0.9.2, 3000 turns at 0.3 rad/s followed by a hold:

| Calculation | Controller faults |
| --- | --- |
| Discrete only (previous) | 77 |
| Continuous only | 9 |
| Discrete, then Continuous | 6 |
| Continuous, then Discrete (current) | 0 |

The table below is from 2026-12-20, for the upstream input only. It was validated with GCC 13.3, `-O2 -DNDEBUG`, and these source pins:

| Ruckig version | Commit | Continuous reproduction | Discrete regression |
| --- | --- | --- | --- |
| 0.9.2 | `7de6b1035e1cad509251b31b3287d10fbcda6baf` | `-111` | PASS |
| 0.12.2 | `9612aa49708e68e0bd9b38ac8bbc60b7b391641b` | `-111` | PASS |
| 0.15.3 | `37b6e7a4c60f5befd2506741d5f7d0ae7eefb3db` | `-111` | PASS |
| 0.17.3 | `cb99a04ce488f83701aaee6efd9c9f0d36a3d43b` | `-111` | PASS |
| 0.19.4 | `a8db97a4e9c55e5160a3855f739fa3b270df8e4c` | `-111` | PASS |

The valid-input check uses `validate_input(input, true, true)`: version 0.9.2
has a non-template member, while newer versions have a defaulted template.
Explicit `validate_input<false>` fails to compile on the older interface.
Both interfaces are covered by the real-library builds above; the failure
snapshot test also passes with 0.9.2, including 20,000 concurrent records.

Each run also checks idle holding, fixed and changing targets, rotation-vector
streams, variable time steps, timeout braking, finite outputs and the unchanged
per-coordinate velocity, acceleration and sampled jerk limits. Invalid limits
still fail. These are Cartesian numerical tests, not a proof of FR3 joint limits,
collision avoidance, physical angular dynamics or hardware operation. The
numbers above count simulated stops; they are not a failure rate of the real robot.
