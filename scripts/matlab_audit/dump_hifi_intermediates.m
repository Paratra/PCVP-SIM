%--------------------------------------------------------------------------
% dump_hifi_intermediates.m
%
% Re-runs Hifi_recon's internal steps explicitly (rather than calling the
% all-in-one function) and saves intermediate spectra so Python can do a
% step-by-step diff to find where the port diverges.
%
% Output: runs/audit_matlab_hifi_intermediates.mat with:
%   IIrawFFT     (N, N, 9)         FFT of each raw frame
%   sep_d{1..3}  (N, N, 3) each    separateBands output for each direction
%   shifted_d{1..3} (2N, 2N, 3)    after placeFreq+NfourierShift, before OTF
%   fine_d{1..3}  (2N, 2N, 3)      after otfToVector (band-OTF applied)
%   fine          (2N, 2N)         sum of all 9 fine bands
%   otfHiFi       (2N, 2N)         apodized OTF (numerator)
%   wDenom_w1     (2N, 2N)         W1 wiener denominator
%   wDenom_w2     (2N, 2N)         W2 wiener denominator
%   apo           (2N, 2N)         apodize_gauss
%   Wk1           (2N, 2N)
%   Wk2           (2N, 2N)
%   mask          (2N, 2N)
%   fftInitialHiFi (2N, 2N)
%   fftFinalHiFi   (2N, 2N)
%   hifi_final     (2N, 2N)
%   par_phaOff_after_subopt (3,)   phaOff per direction after sub_opt=1
%   par_modul_after_subopt  (3,)   |corr| per direction after sub_opt=1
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

% Build params
param.imgSize         = NPixel;
param.micronsPerPixel = double(meta.dx_nm) / 1000.0;
param.cyclesPerMicron = 1.0 / (NPixel * param.micronsPerPixel);
param.NA              = double(meta.NA);
param.lambda          = double(meta.lambda_nm);
param.cutoff          = 1000.0 / (0.5 * param.lambda / param.NA);
param.sampleLateral   = ceil(param.cutoff / param.cyclesPerMicron) + 1;
param.nrBands         = 2;
param.nrDirs          = 3;
param.nrPhases        = 3;
param.attStrength     = 0.9;
param.a               = 1;
param.attFWHM         = 1.0;
param.OtfProvider     = SimOtfProvider(param, param.NA, param.lambda, 1);

% Direction struct
par = struct('px', {}, 'py', {}, 'phaOff', {}, 'K0', {});
for I = 1:3
    par(I).px     = q_true(I, 2);
    par(I).py     = q_true(I, 1);
    par(I).phaOff = 0.0;
    par(I).K0     = sqrt(par(I).px^2 + par(I).py^2);
end
param.Dir = par;

% --- Step 1: FFT of each frame ---
IIrawFFT = zeros(NPixel, NPixel, 9);
for i = 1:9
    IIrawFFT(:,:,i) = fftshift(fft2(Iraw(:,:,i)));
end

% Storage
sep_d        = cell(1, 3);
shifted_d    = cell(1, 3);
fine_d       = cell(1, 3);
par_pha_after = zeros(1, 3);
par_modul_after = zeros(1, 3);

Coarse_frequency = zeros(2*NPixel, 2*NPixel);
Fine_frequency = zeros(2*NPixel, 2*NPixel);

for I = 1:3
    param.fac = [1, 1];
    Separate = separateBands(IIrawFFT(:,:,(I-1)*3+1:I*3), par(I).phaOff, param.nrBands, param.fac);
    [b0, b1] = commonRegion(Separate(:,:,1), Separate(:,:,2), 1, 2, ...
        param.OtfProvider, -par(I).px, -par(I).py, 0.15, 0.15, true);
    b0 = ifft2(fftshift(b0));
    b1 = ifft2(fftshift(b1));
    scal = 1/sum(sum(real(b0).^2 + imag(b0).^2));
    siz = size(b1);
    [x, y] = meshgrid(0:siz(2)-1, 0:siz(1)-1);
    x = x/siz(2); y = y/siz(1);
    b1s = b1 .* exp(2*pi*1i*(-par(I).py*y + (-par(I).px)*x));
    b1s = b1s .* conj(b0);
    corr = sum(sum(b1s)) * scal;
    par(I).phaOff = par(I).phaOff - phase(corr);
    resMag = abs(corr);
    if resMag < 0.35, resMag = 0.7; end
    param.fac(2:param.nrBands) = resMag;
    par_pha_after(I)   = par(I).phaOff;
    par_modul_after(I) = resMag;

    Separate = separateBands(IIrawFFT(:,:,(I-1)*3+1:I*3), par(I).phaOff, param.nrBands, param.fac);
    sep_d{I} = Separate;

    Shifted_local = zeros(2*NPixel, 2*NPixel, 3);
    Shifted_local(:,:,1) = placeFreq(Separate(:,:,1));
    Shifted_local(:,:,2) = placeFreq(Separate(:,:,2));
    Shifted_local(:,:,3) = placeFreq(Separate(:,:,3));
    Shifted_local(:,:,2) = NfourierShift(Shifted_local(:,:,2), -par(I).px, -par(I).py);
    Shifted_local(:,:,3) = NfourierShift(Shifted_local(:,:,3), +par(I).px, +par(I).py);
    shifted_d{I} = Shifted_local;
    Coarse_frequency = Coarse_frequency + Shifted_local(:,:,1) + Shifted_local(:,:,2) + Shifted_local(:,:,3);

    Fine_local = zeros(2*NPixel, 2*NPixel, 3);
    Fine_local(:,:,1) = otfToVector(Shifted_local(:,:,1), param.OtfProvider, 1,  0,         0,        1, 0);
    Fine_local(:,:,2) = otfToVector(Shifted_local(:,:,2), param.OtfProvider, 2, -par(I).px, -par(I).py, 1, 0);
    Fine_local(:,:,3) = otfToVector(Shifted_local(:,:,3), param.OtfProvider, 2,  par(I).px,  par(I).py, 1, 0);
    fine_d{I} = Fine_local;
    Fine_frequency = Fine_frequency + Fine_local(:,:,1) + Fine_local(:,:,2) + Fine_local(:,:,3);
end
fine = Fine_frequency;
fprintf('par_pha_after_subopt = %s\n', mat2str(par_pha_after));
fprintf('par_modul_after_subopt = %s\n', mat2str(par_modul_after));

% --- Wiener filters ---
w1 = 1.2;
w2 = 0.1;
K0  = [par(1).K0, par(2).K0, par(3).K0];
K   = max(ceil(K0));
cutoff = floor(1*K)/param.sampleLateral + 1.0;
otfHiFi = writeApoVector(zeros(2*NPixel,2*NPixel), param.OtfProvider, cutoff);
mask = double(otfHiFi ~= 0);

wF1 = WienerFilterW1_2D(param);
wDenom_w1 = wF1.wDenom;
Wk1 = otfHiFi ./ (wDenom_w1 + w1^2);

wF2 = WienerFilterW2_2D(param);
wDenom_w2 = wF2.wDenom;
ApoFWHM = 0.5*(cutoff-1);
ApoFWHM = min(0.5, round(ApoFWHM*100)/100);
apo = apodize_gauss([2*NPixel, 2*NPixel], struct('rad', ApoFWHM));
Wk2 = apo ./ (wDenom_w2 + w2^2);

fftInitialHiFi = fine .* Wk1 .* mask;
fftFinalHiFi   = fftInitialHiFi .* Wk2 .* mask;
hifi_final = real(ifft2(fftshift(fftFinalHiFi)));
hifi_final(hifi_final<0) = 0;
hifi_final = 255 * hifi_final / max(max(hifi_final));

% Save
out_path = fullfile(root, 'runs', 'audit_matlab_hifi_intermediates.mat');
sep_d1 = sep_d{1}; sep_d2 = sep_d{2}; sep_d3 = sep_d{3};
shifted_d1 = shifted_d{1}; shifted_d2 = shifted_d{2}; shifted_d3 = shifted_d{3};
fine_d1 = fine_d{1}; fine_d2 = fine_d{2}; fine_d3 = fine_d{3};
save(out_path, 'IIrawFFT', 'sep_d1', 'sep_d2', 'sep_d3', ...
     'shifted_d1', 'shifted_d2', 'shifted_d3', 'fine_d1', 'fine_d2', 'fine_d3', ...
     'fine', 'otfHiFi', 'wDenom_w1', 'wDenom_w2', 'apo', ...
     'Wk1', 'Wk2', 'mask', 'fftInitialHiFi', 'fftFinalHiFi', 'hifi_final', ...
     'par_pha_after', 'par_modul_after', 'q_true', '-v7');
fprintf('wrote %s\n', out_path);
