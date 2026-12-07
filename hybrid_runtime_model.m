function model = hybrid_runtime_model(config)
% Parameter order: epsilon_sp, epsilon_sn, stoi_y0, stoi_x0.
% Build once per GP, sample layout and trajectory length. Voltage/current are inputs.
root = fileparts(mfilename('fullpath'));
if nargin == 0, config = struct; end
if ~isfield(config, 'nTest'), config.nTest = 3*(2:150); end
if ~isfield(config, 'timeEnd'), config.timeEnd = 600; end
if ~isfield(config, 'enableGp'), config.enableGp = true; end
if ~isfield(config, 'trainingTimes_s'), config.trainingTimes_s = []; end
if ~isfield(config, 'casadiPath')
    config.casadiPath = getenv('CASADI_MATLAB_DIR');
end
if ~isempty(config.casadiPath), addpath(config.casadiPath); end
import casadi.*
model.dataLoad_s = 0; model.gpFit_s = 0; model.trainingCache_s = 0;
if config.enableGp
    t = tic;
    sp = load(fullfile(root, 'SPMe_1CCC_Simp_3600s_theta_0_all.mat'));
    df = load(fullfile(root, 'DFN_1CCC_SOC0_3600s_theta_0.mat'));
    if isempty(config.trainingTimes_s)
        spIndices = [1, 3*(1:299)]; dfIndices = spIndices;
    else
        [foundSp,spIndices] = ismember(config.trainingTimes_s,sp.time);
        [foundDf,dfIndices] = ismember(config.trainingTimes_s,df.time);
        assert(all(foundSp) && all(foundDf),'RuntimeStudy:Times', ...
            'Requested BOL timestamps must exist in both datasets.');
    end
    gp.x = reshape(sp.xStates(3,spIndices),[],1);
    gp.y = reshape(df.V_m_out(dfIndices),[],1)-reshape(sp.V_m_out(spIndices),[],1);
    gp.spTimes_s = sp.time(spIndices); gp.dfTimes_s = df.time(dfIndices);
    model.dataLoad_s = toc(t);
    t = tic;
    fit = fitrgp(gp.x, gp.y, 'KernelFunction', 'ardsquaredexponential');
    model.gpFit_s = toc(t);
    gp.ell = fit.KernelInformation.KernelParameters(1);
    gp.sf = fit.KernelInformation.KernelParameters(2);
    gp.sn = fit.Sigma;
    gp.beta = fit.Beta;
    t = tic;
    gp.C = gp.sf^2 * exp(-0.5*((gp.x-gp.x')/gp.ell).^2) ...
        + gp.sn^2*eye(numel(gp.x));
    gp.L = chol(gp.C, 'lower');
    gp.alpha = gp.L' \ (gp.L \ (gp.y-gp.beta));
    model.trainingCache_s = toc(t);
    model.gp = gp;
end
model.config = config;
model.scale = [0.5616; 0.7184; 0.9084; 0.0279];
model.lb = 0.5*[0.5600; 0.7184; 0.9084; 0.0279];
model.ub = 1.5*[0.5600; 0.7184; 0.9084; 0.0279];
model.initial = [0.8*0.5600; 0.8*0.7184; 0.95*0.9084; 0.95*0.0279];
t = tic;
state = SX.sym('state', 8);
u = SX.sym('u', 5);
[xn, xp, ce, voltage, features] = SPMe_estfunc3(u(1), ...
    state(1:3), state(4:6), state(7:8), u(3), u(2), 1, u(5), u(4));
step = Function('runtime_step', {state, u}, {[xn;xp;ce], voltage, features(3)});
roll = step.mapaccum('runtime_roll', config.timeEnd);
theta = MX.sym('theta', 4);
current = MX.sym('current', config.timeEnd);
initial = initialState(theta);
[~, voltage, features] = roll(initial, [current';repmat(theta,1,config.timeEnd)]);
voltage = voltage(config.nTest)';
features = features(config.nTest)';
model.trajectory = Function('runtime_trajectory', {theta,current}, {voltage,features});
model.voltageSensitivity = Function('runtime_voltage_sensitivity', {theta,current}, ...
    {voltage,jacobian(voltage,theta)});
if config.enableGp
    model.sensitivity = Function('runtime_sensitivity', {theta,current}, ...
        {voltage,features,jacobian(voltage,theta),jacobian(features,theta)});
end
model.trajectoryBuild_s = toc(t);
voltageFun = model.voltageSensitivity;
model.noCompObjective = @(theta,current,measured) noCompObjective(theta,current,measured,voltageFun);
model.compileNoComp = @(folder) compileNoComp(voltageFun,folder);
if config.enableGp
    model.objective = @(theta, current, measured) numericObjective( ...
        theta, current, measured, model.sensitivity, gp);
    model.symbolic = @(mode) symbolicObjective(model, mode);
    model.compile = @(folder) compileSensitivity(model.sensitivity, folder, gp);
else
    model.objective = model.noCompObjective;
    model.compile = model.compileNoComp;
end
end

function state = initialState(theta)
rn = 1/(96485.33289*(3*theta(2)/5.86e-6)*(5.86e-6)^5);
rp = 1/(96485.33289*(3*theta(1)/5.22e-6)*(5.22e-6)^5);
state = [theta(4)*33133/(rn*10395*(3.3e-14)^2);0;0; ...
    theta(3)*63104/(rp*10395*(4e-15)^2);0;0;0;0];
end

function [value, gradient, detail] = numericObjective(theta, current, measured, fun, gp)
[voltage,x,jv,jx] = fun(theta,current);
voltage = full(voltage); x = full(x);
jv = full(jv); jx = full(jx);
d = x-gp.x';
k = gp.sf^2*exp(-0.5*(d/gp.ell).^2);
ds = x-x';
ks = gp.sf^2*exp(-0.5*(ds/gp.ell).^2);
w = gp.L \ k';
s = ks-w'*w+gp.sn^2*eye(numel(x));
% Symmetrization removes roundoff only; no extra jitter/noise is introduced.
s = (s+s')/2;
[l,flag] = chol(s,'lower');
if flag ~= 0 || any(~isfinite(voltage))
    value = Inf; gradient = nan(4,1); detail = struct('cholFlag',flag);
    return
end
r = measured(:)-voltage-k*gp.alpha-gp.beta;
z = l\r;
q = l'\z;
value = z'*z+2*sum(log(diag(l)));
if nargout > 1
    % d(r'*S^-1*r + log|S|) = 2*q'*dr + trace((S^-1-q*q')*dS).
    sinv = l'\(l\eye(numel(x)));
    h = sinv-q*q';
    b = gp.L'\w;
    gk = -2*q*gp.alpha'-2*h*b';
    gx = sum(gk.*(-d.*k/gp.ell^2),2) ...
        + 2*sum(h.*(-ds.*ks/gp.ell^2),2);
    gradient = jx'*gx-2*jv'*q;
end
if nargout > 2
    detail = struct('quadratic',z'*z,'logdet',2*sum(log(diag(l))), ...
        'voltage',voltage,'soc',x,'residual',r,'cholFlag',flag);
end
end

function [fun, build_s] = symbolicObjective(model, mode)
import casadi.*
t = tic;
theta = MX.sym('theta',4);
current = MX.sym('current',model.config.timeEnd);
measured = MX.sym('measured',numel(model.config.nTest));
gp = model.gp;
if strcmp(mode,'legacy')
    % Original unrolled trajectory and scalar kernel construction.
    state = initialState(theta);
    v = cell(model.config.timeEnd,1); x = v;
    for k = 1:model.config.timeEnd
        [xn,xp,ce,v{k},states] = SPMe_estfunc3(current(k), ...
            state(1:3),state(4:6),state(7:8),theta(2),theta(1),1,theta(4),theta(3));
        state = [xn;xp;ce]; x{k} = states(3);
    end
    voltage = vertcat(v{model.config.nTest});
    features = vertcat(x{model.config.nTest});
else
    [voltage,features] = model.trajectory(theta,current);
end
m = numel(model.config.nTest); n = numel(gp.x);
if strcmp(mode,'legacy')
    k = MX.zeros(m,n); ks = MX.zeros(m,m);
    for i = 1:m
        for j = 1:n
            d = features(i)/gp.ell-gp.x(j)/gp.ell;
            k(i,j) = gp.sf^2*exp(-0.5*d*d);
        end
        for j = 1:m
            d = features(i)/gp.ell-features(j)/gp.ell;
            ks(i,j) = gp.sf^2*exp(-0.5*d*d);
        end
    end
    s = ks-k*(gp.C\k')+gp.sn^2*eye(m);
    mu = k*(gp.C\(gp.y-gp.beta))+gp.beta;
else
    d = repmat(features/gp.ell,1,n)-repmat((gp.x/gp.ell)',m,1);
    ds = repmat(features/gp.ell,1,m)-repmat((features/gp.ell)',m,1);
    k = gp.sf^2*exp(-0.5*d.^2); ks = gp.sf^2*exp(-0.5*ds.^2);
    % A constant triangular solve is cached in the graph, not a GP refit.
    w = solve(DM(gp.L),k','csparse');
    s = ks-w'*w+gp.sn^2*eye(m);
    mu = k*gp.alpha+gp.beta;
end
a = SX.sym('a',m,m);
[~,rr] = qr(a);
logdet = Function('runtime_logdet',{a},{trace(log(rr))});
r = measured-voltage-mu;
f = r'*(s\r)+logdet(s);
fun = Function(['runtime_',mode],{theta,current,measured},{f});
build_s = toc(t);
end

function compiled = compileSensitivity(fun, folder, gp)
compiled = compileFunction(fun,folder);
compiledFun = compiled.fun;
compiled.objective = @(theta,current,measured) numericObjective( ...
    theta,current,measured,compiledFun,gp);
end

function [value,gradient] = noCompObjective(theta,current,measured,fun)
[voltage,jv] = fun(theta,current);
voltage = full(voltage); jv = full(jv);
if any(~isfinite(voltage)) || any(~isfinite(jv(:)))
    value = Inf; gradient = nan(4,1); return
end
r = measured(:)-voltage;
value = r'*r;
gradient = -2*jv'*r;
end

function compiled = compileNoComp(fun,folder)
compiled = compileFunction(fun,folder);
compiledFun = compiled.fun;
compiled.objective = @(theta,current,measured) noCompObjective(theta,current,measured,compiledFun);
end

function compiled = compileFunction(fun, folder)
import casadi.*
if ~exist(folder,'dir'), mkdir(folder); end
old = pwd; cleanup = onCleanup(@() cd(old)); cd(folder);
t = tic;
name = fun.name();
fun.generate([name,'.c']);
compiled.generation_s = toc(t);
t = tic;
if ismac
    library = [name,'.dylib'];
    command = sprintf('clang -O3 -fPIC -dynamiclib %s.c -o %s',name,library);
elseif isunix
    library = [name,'.so'];
    command = sprintf('cc -O3 -fPIC -shared %s.c -lm -o %s',name,library);
else
    error('RuntimeStudy:Compiler','Configure a shared-library C compiler for this platform.');
end
[status,output] = system(command);
assert(status == 0,'RuntimeStudy:Compiler','Compilation failed: %s',output);
compiled.compilation_s = toc(t);
compiled.fun = external(name,fullfile(folder,library));
end
