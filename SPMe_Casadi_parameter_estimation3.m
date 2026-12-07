clear; close all; clc
%% Run configuration
backend = 'compiled'; % 'legacy' (slow), or 'compiled' (C-compiled)
un_level = '05'; % '05', '10', '20'
est_method = 'Hybrid'; % 'Hybrid', 'Static', 'Nocomp'
time_end = 600;
estimation_indices = 3*(1:150); 

if ~strcmp(backend,'legacy')
    fit = run_fast_estimation(backend,est_method,un_level,time_end,estimation_indices);
    return
end
% rng('default')
tic
%% Run the GPR model
run('GPRdemo.m');toc
close all;
clearvars -except sigma_n lengthScales signalVariance X_train K_train K_train_noisy y_train Beta states_selected un_level est_method time_end estimation_indices

%% Import CasADi
casadiPath = getenv('CASADI_MATLAB_DIR');
if ~isempty(casadiPath), addpath(casadiPath); end
import casadi.*
opti = Opti();

%% Load battery parameters
run('Chen_parameters.m')

%% Load current profile and data
load ('DFN_1CCC_SOC0_3600s_theta_0.mat');  I = I(1:time_end); V_m_out = V_m_out(1:time_end); time = time(1:time_end);
V_0_m = V_m_out';
load('SPMe_1CCC_3600s_theta_0.mat'); I = I(1:time_end); V_m_out = V_m_out(1:time_end); time = time(1:time_end);
S_0 = V_m_out;

load (['DFN_1CCC_SOC0_3600s_theta_1_',un_level,'.mat']); V_m_out = V_m_out(1:time_end); time = time(1:time_end);
V_1_m = V_m_out';
load (['SPMe_1CCC_Simp_3600s_theta_1_',un_level,'_all.mat']); I = I(1:time_end);V_m_out = V_m_out(1:time_end); time = time(1:time_end);
S_1 = V_m_out;
    
n_test = estimation_indices;
n_test(1) = [];
%% Select scale of target parameters for each uncertainty 
switch un_level
    case '0'
        scale_epsilon = 1;
        scale_theta = 1;
    case '05'
        scale_epsilon = 0.95;
        scale_theta = 0.975;
    case '10'
        scale_epsilon = 0.9;
        scale_theta = 0.95;
    case '20'
        scale_epsilon = 0.8;
        scale_theta = 0.95;
end
%%
p_epsilonsp = opti.variable(1);
p_epsilonsn = opti.variable(1);
p_stoi_y0 = opti.variable(1);
p_stoi_x0 = opti.variable(1);
opti.subject_to(0.5600*0.5 <= p_epsilonsp <= 0.5600*1.5);
opti.subject_to(0.7184*0.5 <= p_epsilonsn <= 0.7184*1.5);
opti.subject_to(0.9084*0.5 <= p_stoi_y0 <= 0.9084*1.5);
opti.subject_to(0.0279*0.5 <= p_stoi_x0 <= 0.0279*1.5);
opti.set_initial(p_epsilonsp,0.8*0.5600);
opti.set_initial(p_epsilonsn,0.8*0.7184);
opti.set_initial(p_stoi_y0,0.95*0.9084);
opti.set_initial(p_stoi_x0,0.95*0.0279);

%% Save reference parameter values
epsilon_sp_ref = epsilon_sp*scale_epsilon;    % Take the model parameters as the reference
epsilon_sn_ref = epsilon_sn*scale_epsilon;      % Take the model parameters as the reference
stoi_y0_ref = stoi_y0*scale_theta;
stoi_x0_ref = stoi_x0*scale_theta;
%% Assign target parameters 
epsilon_sp = p_epsilonsp; 
epsilon_sn = p_epsilonsn;
stoi_y0 = p_stoi_y0;
stoi_x0 = p_stoi_x0;
%% Computed parameters 
as_n = 3*epsilon_sn/Rn;   %  Active surface area per electrode unit volume 
as_p = 3*epsilon_sp/Rp;   %  Active surface area per electrode unit volume 
rfa_n = 1/(F*as_n*Rn^5);  %  Convenient parameters
rfa_p = 1/(F*as_p*Rp^5);  %  Convenient parameters

%%
Ts = 1;
N = length(time);

%%
if strcmp(est_method,'Static')
    V_t = V_1_m - (V_0_m - S_0);  % Use differenciate voltage
else
    V_t = V_1_m;   % Use DFN measurement only
end

%% Initial values
SOC = 0; % SOC can change from 0 to 1
xn = opti.variable(3,N+1);
xp = opti.variable(3,N+1);
Ce_np = opti.variable(2,N+1);
error = opti.variable(1,N);
X_test = opti.variable(N,6);

stoi_x = (stoi_x100-stoi_x0)*SOC+stoi_x0;
stoi_y = stoi_y0-(stoi_y0-stoi_y100)*SOC;
 
xn(:,1) = [stoi_x*cs_max_n/(rfa_n*10395*Ds_n^2);0;0];
xp(:,1) = [stoi_y*cs_max_p/(rfa_p*10395*Ds_p^2);0;0];
Ce_np(:,1) = [0; 0];
 
%% SPMe model solving  
disp('Start discretization...');tic
 for k = 1:N     
      
     [xn_next,xp_next,Ce_np_next,V_m,xStates_out] = SPMe_estfunc3(I(k),xn(:,k),xp(:,k),Ce_np(:,k),epsilon_sn,epsilon_sp,Ts,stoi_x0,stoi_y0);
     xn(:,k+1) = xn_next;
     xp(:,k+1) = xp_next;
     Ce_np(:,k+1) = Ce_np_next;
     
     error(k) = (V_t(k)-V_m);
     X_test(k,:) = xStates_out';
     
 end
 
 X_test = [X_test(:,states_selected)];
 
 %% construct the objective function
 % Select the datapoints for testing/estimation
 X_test = X_test(n_test,:); 
 error = error(n_test);
 
 if strcmp(est_method,'Hybrid')

     % ARD Squared Exponential Kernel Function
     X_test_scaled = X_test./repmat(lengthScales',size(X_test,1),1);
     X_train_scaled = X_train ./ lengthScales';
     K_test_train = MX.zeros(size(X_test,1), size(X_train, 1));
     K_test_test = MX.zeros(size(X_test,1), size(X_test, 1));

     % covariance matrix
     for i = 1:size(X_test,1)
         for j = 1:size(X_train, 1)
             % Compute the scaled squared Euclidean distance
             diff = X_test_scaled(i, :) - X_train_scaled(j, :);
             dist_sq = dot(diff, diff);  % Squared Euclidean distance
             K_test_train(i, j) = signalVariance^2 * exp(-0.5 * dist_sq);
         end
     end

     for i = 1:size(X_test,1)
         for j = 1:size(X_test, 1)
             % Compute the scaled squared Euclidean distance
             diff = X_test_scaled(i, :) - X_test_scaled(j, :);
             dist_sq = dot(diff, diff);  % Squared Euclidean distance
             K_test_test(i, j) = signalVariance^2 * exp(-0.5 * dist_sq);
         end
     end

     K_n_star = K_test_test - K_test_train*(K_train_noisy\K_test_train') + sigma_n^2 * eye(size(K_test_test));

     % objective function
     y_pred = K_test_train*(K_train_noisy \ (y_train-Beta)) + Beta;
     epsilon_1 = error' - y_pred;

     A = SX.sym('A',length(n_test),length(n_test));
     [Q,R] = qr(A);
     log_det = trace(log(R));
     F_logdet = Function('F_logdet',{A},{log_det});
     obj_value = epsilon_1'*(K_n_star\epsilon_1) + F_logdet(K_n_star);

 elseif strcmp(est_method,'HybridMeanLS')

     % Fast Hybrid-GPR option: use the GP posterior mean as the adaptive
     % residual compensation and solve a least-squares problem on the
     % corrected voltage residual. This avoids forming/inverting the dense
     % symbolic posterior covariance used by the full Hybrid likelihood.
     X_test_scaled = X_test./repmat(lengthScales',size(X_test,1),1);
     X_train_scaled = X_train ./ lengthScales';

     if size(X_test_scaled,2) == 1
         diff = repmat(X_test_scaled,1,size(X_train,1)) ...
             - repmat(X_train_scaled',size(X_test,1),1);
         K_test_train = signalVariance^2 * exp(-0.5 * diff.^2);
     else
         K_test_train = MX.zeros(size(X_test,1), size(X_train, 1));
         for i = 1:size(X_test,1)
             for j = 1:size(X_train, 1)
                 diff = X_test_scaled(i, :) - X_train_scaled(j, :);
                 dist_sq = dot(diff, diff);
                 K_test_train(i, j) = signalVariance^2 * exp(-0.5 * dist_sq);
             end
         end
     end

     y_pred = K_test_train*(K_train_noisy \ (y_train-Beta)) + Beta;
     epsilon_1 = error' - y_pred;
     obj_value = sum(epsilon_1.^2);
 else
     obj_value = sum(error.^2);
 end

%%
 disp('End of discretization...') ;toc
 disp('Start parameter estimation...');
 
%% Least squares as cost function for estimation
opti.minimize(obj_value);

%% Setting of IPOPT in CasADi
options = struct;
optimon.ipopt.max_iter = 1000;
options.ipopt.warm_start_init_point = 'yes';
options.ipopt.accept_every_trial_step = 'yes';
options.ipopt.max_soc = 20;
options.ipopt.mehrotra_algorithm = 'yes';
opti.solver('ipopt',options);
tic
sol = opti.solve();
toc
%% Display the results
epsilonsp_est = sol.value(p_epsilonsp);
epsilonsp_err = (epsilon_sp_ref - epsilonsp_est)/epsilon_sp_ref*100;
epsilonsn_est = sol.value(p_epsilonsn);
epsilonsn_err = (epsilon_sn_ref - epsilonsn_est)/epsilon_sn_ref*100;
stoi_y0_est = sol.value(p_stoi_y0);
stoi_x0_est = sol.value(p_stoi_x0);

%% if it fails to converge
% epsilonsp_est = opti.debug.value(p_epsilonsp);
% epsilonsp_err =(epsilon_sp_ref - epsilonsp_est)/epsilon_sp_ref*100
% epsilonsn_est = opti.debug.value(p_epsilonsn);
% epsilonsn_err = (epsilon_sn_ref - epsilonsn_est)/epsilon_sn_ref*100
% stoi_y0_est = opti.debug.value(p_stoi_y0);
% stoi_y0_err = (stoi_y0_ref - stoi_y0_est)/stoi_y0_ref*100
% stoi_x0_est = opti.debug.value(p_stoi_x0);
% stoi_x0_err = (stoi_x0_ref - stoi_x0_est)/stoi_x0_ref*100
%% compute the error percentage based on the BOL parameter
epsilonsp_err_BOL = (epsilon_sp_ref - epsilonsp_est)/0.5616*100;
epsilonsn_err_BOL = (epsilon_sn_ref - epsilonsn_est)/0.7184*100;
stoi_y0_err_BOL = (stoi_y0_ref - stoi_y0_est)/0.9084*100;
stoi_x0_err_BOL = (stoi_x0_ref - stoi_x0_est)/0.0279*100;
fprintf('epsilon_sp = %.4f, error wrt nominal = %.2f%% \n', epsilonsp_est, epsilonsp_err_BOL);
fprintf('epsilon_sn = %.4f, error wrt nominal = %.2f%% \n', epsilonsn_est, epsilonsn_err_BOL);
fprintf('y100 = %.4f, error wrt nominal = %.2f%% \n', stoi_y0_est, stoi_y0_err_BOL);
fprintf('x100 = %.4f, error wrt nominal = %.2f%% \n', stoi_x0_est, stoi_x0_err_BOL);
