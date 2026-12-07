function fit = run_fast_estimation(backend, method, level, timeEnd, indices)
%RUN_FAST_ESTIMATION Solve the selected historical objective
backend = validatestring(backend,{'fast','compiled'});
method = validatestring(method,{'Hybrid','HybridMeanLS','Static','Nocomp'});
level = validatestring(level,{'05','10','20'});
root = fileparts(mfilename('fullpath'));
df = load(fullfile(root,['DFN_1CCC_SOC0_3600s_theta_1_',level,'.mat']));
sp = load(fullfile(root,['SPMe_1CCC_Simp_3600s_theta_1_',level,'_all.mat']));
current = reshape(sp.I(1:timeEnd),[],1);
indices(1) = [];
target = reshape(df.V_m_out(indices),[],1);
if strcmp(method,'Static')
    df0 = load(fullfile(root,'DFN_1CCC_SOC0_3600s_theta_0.mat'));
    sp0 = load(fullfile(root,'SPMe_1CCC_3600s_theta_0.mat'));
    target = target - reshape(df0.V_m_out(indices),[],1) ...
        + reshape(sp0.V_m_out(indices),[],1);
end

prep = tic;
model = hybrid_runtime_model(struct('timeEnd',timeEnd,'nTest',indices, ...
    'enableGp',ismember(method,{'Hybrid','HybridMeanLS'})));
preparation_s = toc(prep);
objective = model.objective;
compile_s = 0;
if strcmp(backend,'compiled')
    build = tic;
    compiled = model.compile(tempname);
    compile_s = toc(build);
    objective = compiled.objective;
end
if strcmp(method,'HybridMeanLS')
    sensitivity = model.sensitivity;
    if strcmp(backend,'compiled'), sensitivity = compiled.fun; end
    objective = @(theta,i,y) meanObjective(theta,i,y,sensitivity,model.gp);
end
fit = estimate_hybrid_fast(model,current,target,struct('objective',objective));
fit.preparation_s = preparation_s;
fit.gpFit_s = model.gpFit_s;
fit.compile_s = compile_s;
switch level
    case '05', factors = [.95;.95;.975;.975];
    case '10', factors = [.90;.90;.95;.95];
    case '20', factors = [.80;.80;.95;.95];
end
truth = model.scale.*factors;
fit.errorBOL_pct = 100*(fit.theta-truth)./model.scale;
fit.legacyErrorBOL_pct = -fit.errorBOL_pct;
fprintf('%s / %s / %s: %d samples, exit flag %d\n', ...
    backend,method,level,numel(indices),fit.exitflag);
fprintf('Setup %.3f s (GP fit %.3f s), compilation %.3f s, solve %.3f s\n', ...
    fit.preparation_s,fit.gpFit_s,fit.compile_s,fit.solve_s);
disp(table(["epsilon_sp";"epsilon_sn";"stoi_y0";"stoi_x0"],fit.theta, ...
    fit.legacyErrorBOL_pct,'VariableNames',{'parameter','estimate','legacyErrorBOL_pct'}));
if ~fit.success, warning('FastEstimator:Convergence','SQP did not report convergence.'); end
end

function [value,gradient] = meanObjective(theta,current,target,sensitivity,gp)
[v,x,jv,jx] = sensitivity(theta,current);
d = full(x)-gp.x';
k = gp.sf^2*exp(-0.5*(d/gp.ell).^2);
r = target-full(v)-k*gp.alpha-gp.beta;
dMeanDx = (-d.*k/gp.ell^2)*gp.alpha;
value = r'*r;
gradient = -2*(full(jv)'*r + full(jx)'*(dMeanDx.*r));
end
