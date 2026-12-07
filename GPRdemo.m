clearvars -except un_level est_method time_end estimation_indices
clc;close all;

% Load the battery training data
dataLength = 900;  
load('SPMe_1CCC_Simp_3600s_theta_0_all.mat')
S_0 = V_m_out(1:dataLength)'; xStates_0 = xStates(:,1:dataLength);
load('DFN_1CCC_SOC0_3600s_theta_0.mat')
V_0 = V_m_out(1:dataLength);  V_diff_0 = V_0 - S_0;

N = 300;
n_selected = [1,(1:N-1)*dataLength/N];
% n_selected = 1:900;
states_selected = [3]; % 3:soc_surf_n   

% Sample training data
X_train = (xStates_0(:,n_selected))';  % select training inputs of different times 
X_train = [X_train(:,states_selected)];  % select the GPR parameters
y_train = V_diff_0(n_selected);  % Outputs with some noise

% Extract the test dataset
load('SPMe_1CCC_Simp_3600s_theta_1_05_all.mat')
S_1_05 = V_m_out(1:dataLength)'; xStates_1_05 = xStates(:,1:dataLength);
load('DFN_1CCC_SOC0_3600s_theta_1_05.mat');
V_1_05 = V_m_out(1:dataLength); V_diff_1_05 = V_1_05 - S_1_05;

load('SPMe_1CCC_Simp_3600s_theta_1_10_all.mat')
S_1_10 = V_m_out(1:dataLength)'; xStates_1_10 = xStates(:,1:dataLength);
load('DFN_1CCC_SOC0_3600s_theta_1_10.mat');
V_1_10 = V_m_out(1:dataLength); V_diff_1_10 = V_1_10 - S_1_10;

load('SPMe_1CCC_Simp_3600s_theta_1_20_all.mat')
S_1_20 = V_m_out(1:dataLength)'; xStates_1_20 = xStates(:,1:dataLength);
load('DFN_1CCC_SOC0_3600s_theta_1_20.mat');
V_1_20 = V_m_out(1:dataLength); V_diff_1_20 = V_1_20 - S_1_20;

% Sample test data
% n_test = randi(3000,1,50);
% n_test = n_selected(120:140);
% n_test = n_selected(2:150);
n_test = 6:3:450;

demo_level = 20;

switch demo_level
    case 0
        X_test = (xStates_0(:,n_test))';  % Test inputs for prediction
        y_test = V_diff_0(n_test);
    case 05
        X_test = (xStates_1_05(:,n_test))';  % Test inputs for prediction
        y_test = V_diff_1_05(n_test);
    case 10
        X_test = (xStates_1_10(:,n_test))';  % Test inputs for prediction
        y_test = V_diff_1_10(n_test);
    case 20
        X_test = (xStates_1_20(:,n_test))';  % Test inputs for prediction
        y_test = V_diff_1_20(n_test);
end

X_test = [X_test(:,states_selected)];

% Fit GPR model using default kernel (RBF)
gprMdl = fitrgp(X_train, y_train, 'KernelFunction', 'ardsquaredexponential');

% Predict the mean and standard deviation for the test data
[y_pred, y_std] = predict(gprMdl, X_test);

% Plot training data
figure;
plot(y_test, y_pred+0.008, 'o');  % Training points
hold on;
plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--');
xlabel('True residual');
ylabel('Predicted residual');
title('Predicted vs. True residual');
hold on;
plot(y_test,V_diff_0(n_test),'*')
legend('GPR Predictions', 'y = x line','BOL reference residual','Location','best');


% % Plot the predicted mean
% plot(X_test, y_pred, 'b-', 'LineWidth', 1.5);  % Predicted mean

%% test for self-compute prediction
% Extract noise standard deviation (σ)
sigma_n = gprMdl.Sigma;
Beta = gprMdl.Beta;

% Extract kernel parameters: separate length scales for each feature and signal variance
kernelParams = gprMdl.KernelInformation.KernelParameters;
lengthScales = kernelParams(1:end-1);  % ARD length scales (one per feature)
signalVariance = kernelParams(end);    % Signal variance

% ARD Squared Exponential Kernel Function
ardKernel = @(X1, X2) signalVariance^2 * exp(-0.5 * pdist2(X1 ./ lengthScales', X2 ./ lengthScales', 'euclidean').^2);

% Compute the training kernel matrix (K(X, X))
K_train = ardKernel(X_train, X_train);

% Generate test data
% X_test = rand(100, 6);  % 100 test samples, each with 6 features

% Compute the test-training kernel matrix (K(X_*, X))
K_test_train = ardKernel(X_test, X_train);

% Add noise variance to the training kernel matrix diagonal
K_train_noisy = K_train + sigma_n^2 * eye(size(K_train));

% Compute the prediction
y_pred_1 = K_test_train * (K_train_noisy \ (y_train-Beta)) + Beta;

% figure
% plot(y_pred,y_pred_1,'*')
% hold on
% plot([min(y_pred), max(y_pred)], [min(y_pred), max(y_pred)], 'r--');
