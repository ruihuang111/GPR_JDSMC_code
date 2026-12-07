# Run the simulation estimator

## Prerequisites

- **MATLAB R2025a** and **CasADi 3.7.2** were used for verification. Install the CasADi MATLAB build for your operating system and architecture. Add its installation folder to the MATLAB path, or set `CASADI_MATLAB_DIR` in MATLAB with `setenv('CASADI_MATLAB_DIR', '<path-to-casadi>')`.
- **Statistics and Machine Learning Toolbox** is required for GP training (`fitrgp`). The legacy driver runs GP training even when a baseline objective is selected.
- **C compiler** for the compiled backend: `clang` on macOS or `cc` on Linux, available on the system path. This backend is not configured for Windows.

Set MATLAB's current folder to `GPR_JDSMC_code` and keep the supplied `.mat` inputs and helper scripts together.

## Run

Run `SPMe_Casadi_parameter_estimation3.m`. Select the backend at the top:

- `legacy` : legacy CasADi/IPOPT implementation.
- `compiled`: fast implementation with C-generated model/Jacobian
  functions. Requires a C compiler on macOS or Linux. The library is built
  in a temporary directory each run; compilation is timed separately.

Select estumation objective: `Hybrid`, `Static`,`Nocomp` corresponds to different methods in Table 2.

Select uncertainty level: `un_level = 05, 10, 20` correspond to uncertainty level of 5%, 10% and 20% respectively.

The `compiled` backend returns `fit` with estimates, convergence status and separate
preparation, GP fitting, compilation and solve times. 
