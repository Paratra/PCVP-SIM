%--------------------------------------------------------------------------
% run_matlab_audit.m
%
% Step 2 of MATLAB end-to-end audit.  Reads deterministic noiseless SIM
% stacks produced by Python (scripts/matlab_audit/prep_audit_stacks.py),
% runs each official MATLAB method on them, and writes the results to
% runs/audit_matlab.json for diff against Python.
%
% Methods covered:
%    PCASIM-code (Qian et al., eLight 2023, Simulation/Func/):
%        - para_estimation_PCA  (script form, eval'ed)
%        - para_estimation_COR
%        - para_estimation_POP
%        - para_estimation_ACR
%        - para_estimation_IRT
%    FlexSIM (Soubies et al., JMicrosc 2024, src/EstimatePatterns/):
%        - EstimatePatterns  (function form, called directly)
%
% Usage:
%    1. cd to scripts/matlab_audit
%    2. run:    run_matlab_audit
%
% Outputs:
%    runs/audit_matlab.json  with per-seed, per-method q_est / phaOff / time
%
% Author: Ming Song (2026-04-20)
%--------------------------------------------------------------------------

clear; clc;

here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..', '..');
root = char(java.io.File(root).getCanonicalPath());  % absolute path

fprintf('Project root: %s\n', root);

% Add PCASIM Func and Test toolboxes to the MATLAB path
pcasim_func    = fullfile(root, 'third_party', 'PCASIM-code', 'Simulation', 'Func');
pcasim_toolbox = fullfile(root, 'third_party', 'PCASIM-code', 'Test', 'PCASIMtoolbox');
addpath(pcasim_func);
if isfolder(pcasim_toolbox)
    addpath(pcasim_toolbox);
end

% Make sure scripts/matlab_audit/ is on the path too, so our local `phase.m`
% shim (for users without the Signal Processing Toolbox) is found before
% PCASIM's internal calls to phase().  We prepend it to win the lookup.
addpath(here, '-begin');

% Add FlexSIM
flexsim_root = fullfile(root, 'third_party', 'FlexSIM');
if isfolder(flexsim_root)
    addpath(genpath(fullfile(flexsim_root, 'src')));
end

audit_dir = fullfile(root, 'data', 'audit');
runs_dir  = fullfile(root, 'runs');
if ~isfolder(runs_dir); mkdir(runs_dir); end

seeds = [0, 1, 2];
pcasim_methods = {'pca', 'cor', 'pop', 'acr', 'irt'};

results = struct();
results.config = struct('source', 'MATLAB-reference', ...
                         'pcasim_root',  pcasim_func, ...
                         'flexsim_root', flexsim_root);
results.seeds   = seeds;
results.methods = [pcasim_methods, {'flexsim'}];

for s = 1:numel(seeds)
    seed = seeds(s);
    mat_path = fullfile(audit_dir, sprintf('stack_seed_%d.mat', seed));
    fprintf('\n=== seed=%d   (%s) ===\n', seed, mat_path);
    data = load(mat_path);
    Iraw    = double(data.Iraw);        % (H, W, 9)
    q_true  = double(data.q_true);      % (3, 2)
    thetas  = double(data.thetas);      % (3,)
    meta    = data.meta;

    H = double(meta.H);
    W = double(meta.W);
    assert(size(Iraw,1) == H && size(Iraw,2) == W && size(Iraw,3) == ...
           meta.nrDirs * meta.nrPhases, 'Iraw shape mismatch');

    seed_key = sprintf('seed_%d', seed);
    results.(seed_key).q_true     = q_true;
    results.(seed_key).thetas_rad = thetas;

    % ------------------------------------------------------------------
    % PCASIM methods: run each in a fresh workspace snapshot of param
    % so one method's side effects don't leak into the next.
    % ------------------------------------------------------------------
    for mi = 1:numel(pcasim_methods)
        method_name = pcasim_methods{mi};
        fprintf('  [matlab][pcasim] %s ...', method_name);

        t0 = tic;
        try
            res = run_pcasim_method_once(Iraw, meta, method_name);
            dt  = toc(t0);
            q_est_py = [res.py(:), res.px(:)];   % convert MATLAB (px=horiz, py=vert) into Python (qy, qx) = (py, px)
            err_per_dir = sqrt(sum((q_est_py - q_true) .^ 2, 2));
            fprintf(' err_mean=%.6f  t=%.2fs\n', mean(err_per_dir), dt);

            m_rec = struct();
            m_rec.q_est       = q_est_py;                 % (3, 2), (qy, qx)
            m_rec.px          = res.px;
            m_rec.py          = res.py;
            m_rec.phaOff      = res.phaOff;
            m_rec.k0          = res.k0;
            m_rec.err_per_dir = err_per_dir;
            m_rec.err_mean    = mean(err_per_dir);
            m_rec.elapsed_s   = dt;
            results.(seed_key).(method_name) = m_rec;
        catch ME
            fprintf(' ERROR: %s\n', ME.message);
            results.(seed_key).(method_name) = struct('error', ME.message);
        end
    end

    % ------------------------------------------------------------------
    % FlexSIM: EstimatePatterns on the same Iraw
    % ------------------------------------------------------------------
    fprintf('  [matlab][flexsim] EstimatePatterns ...');
    t0 = tic;
    try
        fres = run_flexsim_once(Iraw, meta);
        dt = toc(t0);
        % flexsim returns k in rad / length.  Convert to (qy, qx) pixel offsets
        % same as baselines/flexsim.py's output convention.
        res_m = double(meta.dx_nm) * 1e-9;       % SI metres per pixel
        % meta.dx_nm is in nm; EstimatePatterns uses res in the same unit
        % system as lamb.  baselines/flexsim.py converts to nm, so we follow
        % suit: res = dx in nm, lamb in nm.
        kx = fres.k(:, 1);   % horizontal axis k-component
        ky = fres.k(:, 2);   % vertical
        qy = ky * H * double(meta.dx_nm) / pi;
        qx = kx * W * double(meta.dx_nm) / pi;
        q_est_py = [qy, qx];
        err_per_dir = sqrt(sum((q_est_py - q_true) .^ 2, 2));
        fprintf(' err_mean=%.6f  t=%.2fs\n', mean(err_per_dir), dt);

        fr = struct();
        fr.q_est       = q_est_py;
        fr.k_rad       = fres.k;                  % original rad-per-length form
        fr.phases      = fres.phases;
        fr.err_per_dir = err_per_dir;
        fr.err_mean    = mean(err_per_dir);
        fr.elapsed_s   = dt;
        results.(seed_key).flexsim = fr;
    catch ME
        fprintf(' ERROR: %s\n', ME.message);
        results.(seed_key).flexsim = struct('error', ME.message);
    end
end

%  ----------------------------------------------------------------------
%  Persist as JSON.  jsonencode handles nested struct well.
%  ----------------------------------------------------------------------
out_json = fullfile(runs_dir, 'audit_matlab.json');
txt = jsonencode(results, 'PrettyPrint', true);
fid = fopen(out_json, 'w');  fprintf(fid, '%s', txt);  fclose(fid);
fprintf('\nwrote %s\n', out_json);
fprintf('\nNext step: cd to scripts/matlab_audit, run:  python compare_matlab_python.py\n');


% ------------------------------------------------------------------
% Local helpers
% ------------------------------------------------------------------

function result = run_pcasim_method_once(Iraw, meta, method_name)
% Reconstruct the PCASIM simulation.m workspace, then eval the requested
% ``para_estimation_*`` script.  Returns per-direction struct with
% px, py, phaOff, k0 (MATLAB convention: px=horizontal, py=vertical).

    NPixel = double(meta.H);
    Pixelsize = double(meta.dx_nm) / 1000.0;            % nm -> um
    NA = double(meta.NA);
    lambda_nm = double(meta.lambda_nm);                  % nm (the simulation.m style: "param.lambda" is in nm)

    param = struct();
    param.imgSize = NPixel;
    param.micronsPerPixel = Pixelsize;
    param.cyclesPerMicron = 1.0 / (NPixel * param.micronsPerPixel);
    param.NA = NA;
    param.lambda = lambda_nm;                            % nm, matches simulation.m
    param.cutoff = 1000.0 / (0.5 * param.lambda / param.NA);
    param.sampleLateral = ceil(param.cutoff / param.cyclesPerMicron) + 1;
    param.nrBands = 2;
    param.phaOff = 0;
    param.fac = ones(1, param.nrBands);
    param.attStrength = 0;
    param.OtfProvider = SimOtfProvider(param, param.NA, param.lambda, 1);
    param.nrDirs = double(meta.nrDirs);
    param.nrPhases = double(meta.nrPhases);
    N = param.nrDirs * param.nrPhases;

    % Preprocess (edge fade + Lucy) -- matches simulation.m:58-59
    PSF = abs(otf2psf(param.OtfProvider.otf));
    Temp = importImages(Iraw);
    IIraw = deconvlucy(Temp, PSF, 5);

    IIrawFFT = zeros(NPixel, NPixel, N);
    for I = 1:N
        IIrawFFT(:,:,I) = FFT2D(IIraw(:,:,I), false);
    end

    [xGrid, yGrid] = meshgrid(1:NPixel, 1:NPixel);
    Center = [NPixel/2+1, NPixel/2+1];
    R = sqrt((yGrid - Center(1)).^2 + (xGrid - Center(2)).^2);
    Mask_2NA = double(R <= 1.0 * (param.cutoff / param.cyclesPerMicron + 1));
    NotchFilter0 = getotfAtt(NPixel, param.OtfProvider.cyclesPerMicron, ...
                              0.5 * param.cutoff, 0, 0);
    NotchFilter = NotchFilter0 .* Mask_2NA;

    % Workspace variables the PCASIM scripts read/write.
    Spectra        = cell(1, param.nrDirs);      %#ok<NASGU>
    sub_optimization = 0;                        %#ok<NASGU>
    cor_x          = 0;                          %#ok<NASGU>
    cor_y          = 0;                          %#ok<NASGU>
    error_num      = 1;                          %#ok<NASGU>
    % Filter_size / Mask_size default to 11 / 3 -- matches the Python port's
    % _matlab_method('pca', ..., filter_size=11, mask_size=3) defaults.
    % The PCA script sets them internally at its top, but other methods do
    % not touch them.  Leave them in the workspace so nothing errors.
    Filter_size = 11;                            %#ok<NASGU>
    Mask_size   = 3;                             %#ok<NASGU>

    switch lower(method_name)
        case 'pca',  eval('para_estimation_PCA');
        case 'cor',  eval('para_estimation_COR');
        case 'pop',  eval('para_estimation_POP');
        case 'acr',  eval('para_estimation_ACR');
        case 'irt',  eval('para_estimation_IRT');
        otherwise
            error('Unknown PCASIM method %s', method_name);
    end

    % Read out per-direction results from param.Dir(i)
    px = zeros(param.nrDirs, 1);
    py = zeros(param.nrDirs, 1);
    ph = zeros(param.nrDirs, 1);
    k0 = zeros(param.nrDirs, 1);
    for ii = 1:param.nrDirs
        px(ii) = param.Dir(ii).px;
        py(ii) = param.Dir(ii).py;
        ph(ii) = param.Dir(ii).phaOff;
        if isfield(param.Dir(ii), 'k0')
            k0(ii) = param.Dir(ii).k0;
        else
            k0(ii) = sqrt(px(ii)^2 + py(ii)^2);
        end
    end
    result.px     = px;
    result.py     = py;
    result.phaOff = ph;
    result.k0     = k0;
end


function res = run_flexsim_once(Iraw, meta)
% Call FlexSIM's EstimatePatterns on the same stack.
% Matches baselines/flexsim.py's 2D, eqPh=true, eqOrr=false defaults, and
% the 1_TIRF_Tubulin example script's convention for FlexSIM v1.0.
%
% Use the same field spelling as FlexSIM/Examples/*/ : `ringRegionSearch`
% (NOT `ringMaskLim`).  FlexSIM.CheckParams sets defaults (e.g. nframes)
% so we call it to fill in anything we missed.

    params = struct();
    params.DataPath = '';                       % CheckParams skips file existence if we provide nframes
    params.pathToFlexSIM = fileparts(which('EstimatePatterns'));
    params.lamb = double(meta.lambda_nm);       % nm
    params.Na   = double(meta.NA);
    params.res  = double(meta.dx_nm);           % nm  (same unit as lamb)
    params.nbOr = double(meta.nrDirs);
    params.nbPh = double(meta.nrPhases);
    params.nframes = 1;                         % single time-frame
    params.StackOrder = 'ap';                   % angle outer, phase inner (matches Python)
    params.SzRoiPatt  = [];
    params.SzRoiBack  = [];
    params.maskWF     = 0.3;
    params.ringRegionSearch = [0.0, 1.0];       % FlexSIM example convention
    params.eqPh       = 1;
    params.estiPattLowFreq = 0;
    params.pattAmp    = 1;
    params.damp       = 0.3;
    params.padSz      = 20;
    params.displ      = 0;
    params.verbose    = 0;
    params.sav        = 0;
    params.apodize    = 0;
    params.sepOrr     = 0;
    params.mu         = 1e-6;
    params.regType    = 1;
    params.maxIt      = 40;
    params.stepTol    = 5e-4;
    params.OTFAttStr  = 0;
    params.OTFAttwdth = 0;
    params.parallelProcess = 0;
    params.GPU        = 0;

    % Widefield per orientation = mean over phases (matches baselines/flexsim.py)
    H = double(meta.H);  W = double(meta.W);
    nbOr = params.nbOr;  nbPh = params.nbPh;
    wf = zeros(H, W, nbOr);
    for ii = 1:nbOr
        wf(:,:,ii) = mean(Iraw(:,:, (ii-1)*nbPh + (1:nbPh)), 3);
    end

    % Normalise to [0, 1] (FlexSIM.m:51-52)
    y = Iraw;
    mn = min(y(:)); mx = max(y(:));
    y = (y - mn) / (mx - mn);
    wf_mn = min(wf(:)); wf_mx = max(wf(:));
    wf = (wf - wf_mn) / (wf_mx - wf_mn);

    PosRoiPatt = [1, 1];                    % no ROI cropping
    k_init = 0;                             % 0 triggers cross-corr init

    [k_final, ph_final, k_init_out, ph_init_out] = EstimatePatterns( ...
        params, PosRoiPatt, y, k_init, wf);

    res = struct();
    res.k = k_final;       % (nbOr, 2) -- (kx, ky) rad/length
    res.phases = ph_final;
    res.k_init = k_init_out;
    res.ph_init = ph_init_out;
end
