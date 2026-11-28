# Predictive DBD Skill Check

Experimental GPLv3 add-on based on [Manuteaa/dbd_autoSkillCheck](https://github.com/Manuteaa/dbd_autoSkillCheck).

Install: `python -m pip install -r requirements_predictive.txt`

Test: `python -m dbd.predictive_macro --dry-run --any-window --debug-dir debug_shots`

Run offline tests: `python -m unittest discover -s tests -p "test_predictive*.py" -v` and `python benchmark.py`.

F8 pauses; F9 stops. Live Windows testing requires explicit `--live`. Tune `--latency-ms` and `--entry-offset-deg` in a simulator. Synthetic tests do not prove real gameplay accuracy. Use only authorized testing environments; automation may violate game rules. The original GPLv3 license remains intact.
