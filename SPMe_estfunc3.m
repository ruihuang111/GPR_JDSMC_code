function [xn_next,xp_next,Ce_np_next,V_mo,xStates] = SPMe_estfunc3 (I,xn_cur,xp_cur,Ce_np_cur,p_epsilonsn,p_epsilonsp,Ts,p_stoi_x0,p_stoi_y0)

%% Measured OCV parameters
epsilon_sp = p_epsilonsp;
epsilon_sn = p_epsilonsn;
stoi_x100 = 0.9014*1;
stoi_y100 = 0.27*1;
stoi_x0 = p_stoi_x0;
stoi_y0 = p_stoi_y0;
%% Chen's other parameters
epsilon_e_n = (0.335+0.25)/2;
epsilon_e_p = (0.335+0.25)/2;
epsi_sep = 0.47;
kn = 6.7160e-12;
kp = 3.5446e-11;
kappa = 0.9487;
t_plus = 0.2594;
De = 1.7694e-10;
Ds_n = 3.3e-14;
Ds_p = 4e-15;
%% Qingzhi's other parameters
% epsilon_e_n = 0.3559;
% epsilon_e_p = 0.3559;
% epsi_sep = 0.4819;
% kn = 6.7025e-12;
% kp = 3.6464e-11;
% kappa = 1.0733;
% t_plus = 0.2015;
% De = 2.5066e-10;
% Ds_n = 6.6818e-13;
% Ds_p = 4.0627e-15;
%% Parameters in commom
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
kappa_eff_sep = kappa*(epsi_sep^1.5);
as_n = 3*epsilon_sn/Rn;
as_p = 3*epsilon_sp/Rp;
Vn = Ar_n*Ln;
Vp = Ar_p*Lp;
rfa_n = 1/(F*as_n*Rn^5);
rfa_p = 1/(F*as_p*Rp^5);

%% Negative electrode three-state state space model for the particle
An = [0 1 0;0 0 1; 0 -(3465*(Ds_n^2)/Rn^4) -(189*Ds_n/Rn^2)];
Bn = [0;0;-1];
Cn = rfa_n*[10395*Ds_n^2 1260*Ds_n*Rn^2 21*Rn^4];
Dn = [0];

%% Positive electrode three-state state space model for the particle
Ap = [0 1 0;0 0 1; 0 -(3465*(Ds_p^2)/Rp^4) -(189*Ds_p/Rp^2)];
Bp = [0;0;-1];
Cp = rfa_p*[10395*Ds_p^2 1260*Ds_p*Rp^2 21*Rp^4];
Dp = [0];

%% Electrolyte concentration (boundary)
epsi_e = epsilon_e_n;
epsi_n = epsi_e;
gamak = (1-t_plus)/(F*Ar_n);

a_p0 =  -(861470818036363350116650002266536*epsi_n*epsi_sep^(3/2) + 9408126880630107114529943393067*epsi_n^(3/2)*epsi_sep + 133595401704947513588597985661860*epsi_n^(5/2) + 59271199347969668977610120825136*epsi_sep^(5/2))/(885443715538058477568*De*epsi_n^(3/2)*epsi_sep^(3/2)*(23729891576419966*epsi_n + 1770887431076117*epsi_sep));
b_p0 = (10005376170368243727572786501173029165093451132494604498550212087083751263089889024*epsi_n*epsi_sep^4 + 339063137833242250763345947871294659145374370532520699818750855944421000525516000*epsi_n^4*epsi_sep + 1991198357367298664771433826220905659533808478515343956297310707128673204699456000*epsi_n^5 + 326616175708804789147026173844824397788330462258596596588959980085671013139148800*epsi_sep^5 + 70884816238697108610900131788805299059083655277109067516205435967067381596603961547*epsi_n^2*epsi_sep^3 + 17503336390750479458472689125376349464874370860441563495980986971424426872661450*epsi_n^3*epsi_sep^2 + 107421719924885443449939735519594730178119483538388288908706524098701318848852240*epsi_n^(3/2)*epsi_sep^(7/2) + 3124603654649766990761131302908245417082392305115329003801114553555894997984704320*epsi_n^(5/2)*epsi_sep^(5/2) + 21733976812409541213609061507809290224732901039587932414940505083601390030466201600*epsi_n^(7/2)*epsi_sep^(3/2))/(1306684288976403699699358492537989931991040*De*epsi_n^(1/2)*epsi_sep^(3/2)*(2932066978031150561007770110743347109988322986088*epsi_n*epsi_sep^(5/2) + 459836248543411033322937842099687545266888573342*epsi_n^(5/2)*epsi_sep + 3170204397566675566700636857099689540137828696760*epsi_n^(7/2) + 104962621950126428042449790681193440832462876912*epsi_sep^(7/2) + 20442609108252715977175690876820142567952604057776*epsi_n^2*epsi_sep^(3/2) + 16660733642877212443077676091160518542127080839*epsi_n^(3/2)*epsi_sep^2));

a_n0 = (827852444649578427085517608056932*epsi_n*epsi_sep^(3/2) + 9408126880630107114529943393067*epsi_n^(3/2)*epsi_sep + 118542398695939337955220241650272*epsi_n^(5/2) + 66797700852473756794298992830930*epsi_sep^(5/2))/(885443715538058477568*De*epsi_n^(3/2)*epsi_sep^(3/2)*(23729891576419966*epsi_n + 1770887431076117*epsi_sep));
b_n0 = (11157123710217850623701305410960527293796215865349497556006254291741831436635367456*epsi_n*epsi_sep^4 + 316658867253081630730782458925393769903680827188656997201278631774276871798405760*epsi_n^4*epsi_sep + 1766837979072391697128390764538252514048674654467707605885625949874419409895731200*epsi_n^5 + 467510196339544349427911583802327806974184061324572791295760832064308352849225000*epsi_sep^5 + 70099873283808439733950362070934608353720127973433475288655737045829323602876929003*epsi_n^2*epsi_sep^3 + 17503336390750479458472689125376349464874370860441563495980986971424426872661450*epsi_n^3*epsi_sep^2 + 127958967956699345146456267053337211983005231603596682974722729588000103515369960*epsi_n^(3/2)*epsi_sep^(7/2) + 3161194509996544238763524950835006709420740658279824224696997891997929502236027280*epsi_n^(5/2)*epsi_sep^(5/2) + 20230762277833664644425052479070393761714535556805773599395285728677128700338086400*epsi_n^(7/2)*epsi_sep^(3/2))/(1306684288976403699699358492537989931991040*De*epsi_n^(1/2)*epsi_sep^(3/2)*(3051135687798913063854203483921518325063075841424*epsi_n*epsi_sep^(5/2) + 433179074714807485887512055849745023975530529546*epsi_n^(5/2)*epsi_sep + 2812998268263388058161336737565175894913570130752*epsi_n^(7/2) + 118291208864428201760162683806164701478141898810*epsi_sep^(7/2) + 19644848752808707268617659372739256882990069504312*epsi_n^2*epsi_sep^(3/2) + 16660733642877212443077676091160518542127080839*epsi_n^(3/2)*epsi_sep^2));

Aep = [-1/b_p0 0; 0 -1/b_n0];
Bep = gamak*[1;1];
Cep = [a_p0/b_p0 0; 0 a_n0/b_n0];
Dep = [0];

%% Negative electrode
[n,m] = size(An);
A_dn = eye(n)+An*Ts;
B_dn = Bn*Ts;

a_n = A_dn;
b_n = B_dn;
c_n = Cn;
d_n = Dn;

%% Positive electrode
[n,m] = size(Ap);
A_dp = eye(n)+Ap*Ts;
B_dp = Bp*Ts;
a_p = A_dp;
b_p = B_dp;
c_p = Cp;
d_p = Dp;

%% Electrolyte
[n,m] = size(Aep);
Ae_dp = eye(n)+Aep*Ts;
Be_dp = Bep*Ts;
ae_p = Ae_dp;
be_p = Be_dp;
ce_p = Cep;
de_p = Dep;

%% Electrolyte concentration (boundary)
Ce_np_next = ae_p*Ce_np_cur+be_p*I;
yep = ce_p*Ce_np_next;
  
vel = (-I*(0.5*Lp+0.5*Ln)/(Ar_n*kappa_eff)+(-I*Lsep)/(Ar_n*kappa_eff_sep)...
    +(2*R*T*(1-t_plus)*(1+0)*log((1000+yep(1))/(1000+yep(2))))/F);
  
%% Negative electrode three-state state space model for the particle
Jn = I/Vn;
ut_n = Jn;

xn_next = a_n*xn_cur+b_n*ut_n;
yn = c_n*xn_next;

j0_n = F*kn*((1000)*(cs_max_n-yn)*yn)^(0.5);
k_n = Jn/(2*as_n*j0_n);
eta_n = (R*T*log(k_n+(k_n^2+1)^0.5))/(F*0.5);

x_surf = yn/cs_max_n;
   
Un= 1.9793.*exp(-39.3631.*x_surf)+0.2482...
           -0.0909*tanh(29.8538.*(x_surf-0.1234))...
           -0.04478*tanh(14.9159.*(x_surf-0.2769))...
           -0.0205*tanh(30.4444.*(x_surf-0.6103));   

%% Positive electrode three-state state space model for the particle
Jp = -I/Vp;
ut_p = Jp;
 
xp_next = a_p*xp_cur+b_p*ut_p;
yp = c_p*xp_next;

j0_p = F*kp*((1000)*(cs_max_p-yp)*yp)^0.5;
k_p = Jp/(2*as_p*j0_p);
eta_p = (R*T*log(k_p+(k_p^2+1)^0.5))/(F*0.5);

y_surf = yp/cs_max_p;

Up=-0.809.*y_surf+4.4875-0.0428.*tanh(18.5138.*(y_surf-0.5542))-...
      17.7326*tanh(15.789.*(y_surf-0.3117))+...
      17.5842*tanh(15.9308.*(y_surf-0.312));

eata = eta_p-eta_n;

V_mo = (Up-Un) + eata + vel - Rf*I/(Ar_n*Ln*as_n);

%% state calculation for GPR
soc_surf_p = (yp/cs_max_p - stoi_y0)/(stoi_y100-stoi_y0);
soc_surf_n = (yn/cs_max_n - stoi_x0)/(stoi_x100-stoi_x0);

c_p_avg = rfa_p*[10395*Ds_p^2 567*Ds_p*Rp^2 3*Rp^4];
c_n_avg = rfa_n*[10395*Ds_n^2 567*Ds_n*Rn^2 3*Rn^4];

yp_avg = c_p_avg*xp_next;
soc_avg_p = (yp_avg/cs_max_p - stoi_y0)/(stoi_y100-stoi_y0);

yn_avg = c_n_avg*xn_next;
soc_avg_n = (yn_avg/cs_max_n - stoi_x0)/(stoi_x100-stoi_x0);

yep_n = yep(2);
xStates = [I;soc_surf_p; soc_surf_n; soc_avg_p; soc_avg_n; yep_n];

end

