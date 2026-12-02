import math

from onnarchsim.workflow.energy import energy_calculator


MZM_CFGS = {
    "modulation_speed": 50,
    "testing_bit": 1,
    "efficiency": 100,
    "extinction_ratio": 5,
    "area": 1,
}


def test_computation_latency_in_seconds():
    work_freq = 5  # GHz
    device_db = {
        "mzm": {"mzm_a": {"cfgs": MZM_CFGS}},
        "on_chip_laser": {"laser_a": {"cfgs": {"wall_plug_eff": 0.2, "area": 1}}},
    }
    sub_arch = {
        "tiles": 1,
        "cores_per_tile": 1,
        "dataflow": "weight_stationary",
        "core": {
            "height": 1,
            "width": 1,
            "work_freq": work_freq,
            "precision": {"in_bit": 4, "out_bit": 4},
            "devices": {"mzm": ["mzm_a"], "on_chip_laser": ["laser_a"]},
            "device_counter_function": None,
            "netlist": {
                "instances": {
                    "laser": ["on_chip_laser", 0],
                    "mzma": ["mzm", 0],
                    "mzmb": ["mzm", 0],
                    "node1": ["node", 0],
                },
                "operand_1": ["mzma"],
                "operand_2": ["mzmb"],
            },
            "node": {
                "devices": {},
                "device_counter_function": None,
                "netlist": {"instances": {}},
            },
        },
    }
    # (iter_N, iter_D, iter_M, N, D, M, forward_factor_w, forward_factor_x)
    cycles = {"layer": (1, 1, 10, 1, 1, 1, 1, 1)}

    _, latency = energy_calculator(sub_arch, device_db, {}, cycles, 0)

    # 10 switching cycles at 5 GHz = 2 ns; 11 cycles incl. one reload = 2.2 ns
    assert math.isclose(latency["total_tuning_latency"], 10 / work_freq * 1e-9)
    assert math.isclose(latency["total_static_latency"], 11 / work_freq * 1e-9)


if __name__ == "__main__":
    test_computation_latency_in_seconds()
