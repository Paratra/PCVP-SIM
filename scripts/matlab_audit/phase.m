function p = phase(z)
%PHASE  Local drop-in shim for the Signal Processing Toolbox function.
%
%   phase(z) = angle(z)   when z is a scalar (which is the usage pattern
%   inside PCASIM-code/Simulation/Func/ para_estimation_{COR,POP,ACR,IRT}.m
%   -- always called on sum(sum(X)), i.e. a single complex scalar).
%
%   For vectors / matrices the Signal Processing Toolbox's phase() performs
%   an unwrap across samples; we fall back to angle() which is equivalent
%   for a scalar, and still produces a well-defined answer otherwise.
%
%   Added by MATLAB audit so the toolbox dependency is optional.
    p = angle(z);
end
