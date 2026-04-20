# Test Fixtures

Place the four Sino Geotechnology drawings here:

  040904.jpg   (JG-040904 — 12 boreholes, 1:180)
  040906.jpg   (JG-040906 — 8 boreholes, 1:400)
  040914.jpg   (JG-040914 — 12 boreholes, 1:500)
  041007.jpg   (JG-041007 — 5 boreholes, 1:300)

conftest.py will auto-copy from /mnt/user-data/uploads/ when available.

Run fast tests (no fixtures needed):
  pytest tests/test_transform.py tests/test_north_arrow.py -v

Run all offline tests (fixtures required):
  pytest tests/ -m "not api" -v
