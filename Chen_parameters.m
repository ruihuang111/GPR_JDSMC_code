%%% SPMe parameters from Chen's JES paper  
%% OCV parameters
epsilon_sn = 0.7184;
epsilon_sp = 0.5616;
stoi_x100 = 0.9014;
stoi_y100 = 0.27;
stoi_x0 = 0.0279;
stoi_y0 = 0.9084;
%% other parameters
epsilon_e_n = (0.335+0.25)/2;
epsilon_e_p = (0.335+0.25)/2;
epsilon_e_sep = 0.47;
kn = 6.7160e-12;
kp = 3.5446e-11;
kappa = 0.9487;
t_plus = 0.2594;
De = 1.7694e-10;
Ds_n = 3.3e-14;
Ds_p = 4e-15;
%% Parameters in commom (From Chen's JES paper)
Ln = 85.2e-6;
Lp = 75.6e-6;
Lsep = 12e-6;
Rn = 5.86e-6;
Rp = 5.22e-6;
Ar_n = 0.1027;
Ar_p = 0.1027;
F = 96485.33289;
R = 8.314472;
T = 298.15;
Lc = Ln+Lp+Lsep;
Rf = 0;
cs_max_n = 33133;
cs_max_p = 63104;
kappa_eff = kappa*(epsilon_e_n^1.5);
kappa_eff_sep = kappa*(epsilon_e_sep^1.5);
Vn = Ar_n*Ln;      % electrode volume
Vp = Ar_p*Lp;