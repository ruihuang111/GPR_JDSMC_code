function result = estimate_hybrid_fast(model, current, measured, options)
%ESTIMATE_HYBRID_FAST Solve the original full-covariance objective with cached model.
% Prepare model once with hybrid_runtime_model. Supply exactly timeEnd current
% samples and measured voltages at model.config.nTest (in that order).
% options.objective may be the handle returned by model.compile(folder).
if nargin < 4, options = struct; end
if ~isfield(options,'initial'), options.initial = model.initial; end
if ~isfield(options,'objective'), options.objective = model.objective; end
current = current(:); measured = measured(:);
validateattributes(current,{'double'},{'real','finite','numel',model.config.timeEnd});
validateattributes(measured,{'double'},{'real','finite','numel',numel(model.config.nTest)});
initial = options.initial(:);
validateattributes(initial,{'double'},{'real','finite','numel',4});
assert(all(initial>=model.lb & initial<=model.ub), ...
    'RuntimeStudy:Initial','Initial parameters must satisfy the original bounds.');
t = tic;
solverOptions = optimoptions('fmincon','Algorithm','sqp','Display','off', ...
    'SpecifyObjectiveGradient',true,'MaxIterations',1000, ...
    'MaxFunctionEvaluations',5000,'OptimalityTolerance',1e-8, ...
    'StepTolerance',1e-12,'ConstraintTolerance',1e-10);
if isfield(options,'solverOptions'), solverOptions = options.solverOptions; end
[z,value,flag,stats] = fmincon(@(z) scaled(z,model.scale,options.objective,current,measured), ...
    initial./model.scale,[],[],[],[],model.lb./model.scale,model.ub./model.scale,[],solverOptions);
elapsed = toc(t);
result = struct('theta',z.*model.scale,'objective',value,'success',flag>0, ...
    'exitflag',flag,'solve_s',elapsed,'solverStatistics',stats);
end

function [f,g] = scaled(z,scale,objective,current,measured)
[f,g] = objective(z.*scale,current,measured);
g = g.*scale;
end
