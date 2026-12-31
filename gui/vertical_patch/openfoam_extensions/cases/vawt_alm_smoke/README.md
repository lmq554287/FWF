# OpenFOAM adapter template

This is a minimal 2D channel case used to prove the Python → OpenFOAM
integration path. It is **not** the floating-wind CFD model.

The adapter copies this directory to a case folder, replaces the inlet speed,
then can run `blockMesh` and `simpleFoam` when a local OpenFOAM/blueCFD
installation is detected.

The next CFD coupling step is to replace this channel with a turbine/rotor
case and connect the C core's actuator loads to an actuator-line source term.
