# VASP parser fixture excerpts

Copied from `/home/ckelly/src/Lightshow/notebooks/local_test_dir/mp-72/VASP/000_Ti`.
These are minimal excerpts, not complete VASP output files:

- `POTCAR`: original lines 29–33, including the atomic configuration and 1s energy.
- `OSZICAR`: original lines 27–28, including the ionic F=/E0= summary.
- `OUTCAR`: original line 2205 (Fermi energy), lines 12286–12288 (imaginary dielectric header),
  and lines 43132–43134 (three consecutive nonzero dielectric rows).

Tests use these checked-in excerpts without requiring the development machine's
full VASP results, a POTCAR library, remote compute, or Materials Project access.
