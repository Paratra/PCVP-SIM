%--------------------------------------------------------------------------
% dump_subopt_details.m
%
% For direction 1 ONLY, dumps every variable inside the sub_optimization
% block of Hifi_recon.m so Python can match each one exactly.
%
% Output: runs/audit_matlab_subopt_d1.mat with:
%   sep_seed   (N, N, 3)  -- separateBands output with fac=[1,1], phaOff=0
%   b0_freq    (N, N)     -- commonRegion's first output (band0 in centered freq)
%   b1_freq    (N, N)     -- commonRegion's second output (band1 in centered freq)
%   b0_sp      (N, N)     -- ifft2(fftshift(b0_freq))
%   b1_sp      (N, N)     -- ifft2(fftshift(b1_freq))
%   b1s        (N, N)     -- b1_sp .* exp(2π·i·(-py·y + (-px)·x))
%   b1s_conjb0 (N, N)     -- b1s .* conj(b0_sp)
%   scal       scalar     -- 1/sum(|b0_sp|^2)
%   corr       complex    -- sum(b1s_conjb0) * scal
%--------------------------------------------------------------------------

clear; clc;
here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..', '..');
root = char(java.io.File(root).getCanonicalPath());

addpath(fullfile(root, 'third_party', 'PCASIM-code', 'Simulation', 'Func'));
addpath(fullfile(root, 'third_party', 'PCASIM-code', 'Test', 'PCASIMtoolbox'));
addpath(here, '-begin');

data = load(fullfile(root, 'data', 'audit', 'stack_seed_0.mat'));
Iraw   = double(data.Iraw);
q_true = double(data.q_true);
meta   = data.meta;
NPixel = double(meta.H);
Iraw = Iraw * (255.0 / max(Iraw(:)));

param.imgSize         = NPixel;
param.micronsPerPixel = double(meta.dx_nm) / 1000.0;
param.cyclesPerMicron = 1.0 / (NPixel * param.micronsPerPixel);
param.NA              = double(meta.NA);
param.lambda          = double(meta.lambda_nm);
param.cutoff          = 1000.0 / (0.5 * param.lambda / param.NA);
param.sampleLateral   = ceil(param.cutoff / param.cyclesPerMicron) + 1;
param.nrBands         = 2;
param.attStrength     = 0.9;
param.a               = 1;
param.attFWHM         = 1.0;
param.OtfProvider     = SimOtfProvider(param, param.NA, param.lambda, 1);

% Direction 1
I = 1;
px = q_true(I, 2);
py = q_true(I, 1);
fprintf('px = %g, py = %g\n', px, py);

% FFT
IIrawFFT = zeros(NPixel, NPixel, 3);
for i = 1:3
    IIrawFFT(:,:,i) = fftshift(fft2(Iraw(:,:,(I-1)*3+i)));
end

% sub_optimization step-by-step
phaOff_seed = 0;
fac_seed = [1, 1];
sep_seed = separateBands(IIrawFFT, phaOff_seed, 2, fac_seed);

dist = 0.15;
[b0_freq, b1_freq] = commonRegion(sep_seed(:,:,1), sep_seed(:,:,2), 1, 2, ...
    param.OtfProvider, -px, -py, dist, dist, true);

b0_sp = ifft2(fftshift(b0_freq));
b1_sp = ifft2(fftshift(b1_freq));
scal = 1 / sum(sum(real(b0_sp).^2 + imag(b0_sp).^2));
siz = size(b1_sp);
[x, y] = meshgrid(0:siz(2)-1, 0:siz(1)-1);
x = x/siz(2); y = y/siz(1);
b1s = b1_sp .* exp(2*pi*1i*(-py*y + (-px)*x));
b1s_conjb0 = b1s .* conj(b0_sp);
corr_val = sum(sum(b1s_conjb0)) * scal;

fprintf('|corr| = %g, phase(corr) = %g rad\n', abs(corr_val), angle(corr_val));
fprintf('scal = %g\n', scal);
fprintf('sum |b0_sp|^2 = %g, sum |b1_sp|^2 = %g\n', sum(sum(abs(b0_sp).^2)), sum(sum(abs(b1_sp).^2)));
fprintf('sum b1s_conjb0 = %g + %gi\n', real(sum(b1s_conjb0(:))), imag(sum(b1s_conjb0(:))));

out_path = fullfile(root, 'runs', 'audit_matlab_subopt_d1.mat');
save(out_path, 'sep_seed', 'b0_freq', 'b1_freq', 'b0_sp', 'b1_sp', ...
     'b1s', 'b1s_conjb0', 'scal', 'corr_val', 'px', 'py', '-v7');
fprintf('wrote %s\n', out_path);
