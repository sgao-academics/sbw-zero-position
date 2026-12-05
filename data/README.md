# Third-party data

The five scripts in the external group read three public deposits. None of them
is redistributed here: download them yourself and unpack them into the layout
below. Total download is about 120 MB, about 320 MB once unpacked.

The package looks for them under `data/external/`. To keep them somewhere else,
set `SBW_DATA_DIR` to that directory before running `run_all.py`:

```bash
export SBW_DATA_DIR=/path/to/external      # PowerShell: $env:SBW_DATA_DIR="D:\data\external"
python run_all.py --ext-only
```

## 1. ITEAM / Volvo ESR 2 -- steer-by-wire force feedback

Used by `validate_l2.py`.

| | |
|:--|:--|
| Source | <https://zenodo.org/records/3263796> |
| File | `ESR2_SteerByWireForceFeedback.zip` (about 10 MB) |
| Licence | CC BY 4.0 |
| Sink | `data/external/esr2_sbw/` |

Unpack so that the rig recordings sit at
`data/external/esr2_sbw/ESR2_SteerByWireForceFeedback/_TestRigData/`; the six
`.mat` files there are the frequency-response and on-centre recordings at
75 km/h, and `D3p5_read_me_SbWFFb.pdf` is the deposit's own documentation.

## 2. ITEAM / Volvo ESR 3 -- electric power steering measurements

Used by `esr3_actuator_params.py`, `esr3_cogging.py` and `validate_l2_esr3.py`.

| | |
|:--|:--|
| Source | <https://zenodo.org/records/3263798> |
| Files | `ESR3_EPAS_measurement&validation.zip` (85 MB), `ESR3_HIL&DILtests.zip` (17 MB) |
| Licence | CC BY 4.0 |
| Sink | `data/external/iteam/ESR_3263798/` |

`code/get_iteam.py` performs this download and unpack for you; it is the route
the results in `results/` were produced through.

```bash
python code/get_iteam.py
```

The archives nest one level deep, so the path ends up doubled. That is expected:

```
data/external/iteam/ESR_3263798/
    ESR3_EPAS_measurement&validation.zip
    ESR3_EPAS_measurement&validation/
        ESR3_EPAS_measurement&validation/
            steering_hil_measurement_1/   quasi-static characterisation
            steering_hil_measurement_2/   the two rate sweeps
    ESR3_HIL&DILtests.zip
    ESR3_HIL&DILtests/
        ESR3_HIL&DILtests/
```

The `&` in those names is legal but awkward at a shell prompt: quote the path,
or let `paths.py` do the joining and never type it.

## 3. commaSteeringControl -- real driving data

Used by `probe_zero_bias_comma.py`, which reads
`data/external/comma_steering/GENESIS_G70_2018.zip` (26 MB) directly, without
unpacking it.

| | |
|:--|:--|
| Source | <https://huggingface.co/datasets/yangyangchen01/commaSteeringControl> |
| File | `data/GENESIS_G70_2018.zip` inside that dataset repository |
| Sink | `data/external/comma_steering/GENESIS_G70_2018.zip` |

```bash
curl -L -o data/external/comma_steering/GENESIS_G70_2018.zip \
  https://huggingface.co/datasets/yangyangchen01/commaSteeringControl/resolve/main/data/GENESIS_G70_2018.zip
```

`code/fetch_comma_steering.py` inventories the repository and lists the vehicle
packages with their sizes, which is how this file was chosen; it is a probe, not
a downloader for the analysis input.

## Licences

The two Zenodo deposits are CC BY 4.0 and ask to be cited as their own records
describe. The comma.ai derived driving data follows the terms of its original
release; check them before redistributing anything derived from it. Nothing in
this package is a redistribution of any of the three.
