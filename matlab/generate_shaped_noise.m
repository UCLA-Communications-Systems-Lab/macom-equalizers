function [noise, taps, state] = generate_shaped_noise(n_samples, rms_v, seed, fs, n_taps, state)
%Example
%state = [];
%
%[noise1, taps, state] = generate_shaped_noise( ...
%    100000, 1e-3, 123, 6.4e12, [], state);
%
%[noise2, taps, state] = generate_shaped_noise( ...
%    100000, 1e-3, 123, 6.4e12, [], state);
%passing state makes fresh noise, ommitting it generates the same sequence,
%changing seed can also help

if nargin < 2 || isempty(rms_v), rms_v = 1e-3; end
if nargin < 3 || isempty(seed), seed = 42; end
if nargin < 4 || isempty(fs), fs = 6.4e12; end
if nargin < 6 || isempty(state)
    state = struct();
    if nargin < 5 || isempty(n_taps)
        n_taps = 2 * max(1, round(16384 * sqrt(n_samples / 4194304))) + 1;
    end
    state.taps = design_noise_fir(rms_v, fs, n_taps);
    state.stream = RandStream('mt19937ar', 'Seed', seed);
    state.history = randn(state.stream, n_taps - 1, 1);
    state.n_fft = 0;
end
taps = state.taps;
n_taps = numel(taps);

white = [state.history; randn(state.stream, n_samples, 1)];
state.history = white(end-n_taps+2:end);

n_fft = 2^nextpow2(numel(white) + n_taps - 1);
if state.n_fft ~= n_fft
    state.tap_fft = fft(taps, n_fft);
    state.n_fft = n_fft;
end
filtered = real(ifft(fft(white, n_fft) .* state.tap_fft));
noise = filtered(n_taps : n_taps + n_samples - 1);
end

function taps = design_noise_fir(rms_v, fs, n_taps)

f_hz = [0 10 20 30 40 50 60 70 80 90 95 100 ...
    105 110 115 120 125 130 140 150 160 170 ...
    180 190 200 210 220]' * 0.8e9;
v_curve = [2.2 2.4 2.6 2.8 2.95 3.1 3.25 3.4 ...
    3.55 3.60 3.64 3.65 3.58 3.44 3.22 2.92 ...
    2.555 2.22 1.60 1.00 0.54 0.25 0.08 0 0 0 0]';
amplitude = v_curve / max(v_curve);

n_freqs = max(65537, 2^nextpow2(n_taps) + 1);
grid_hz = linspace(0, fs/2, n_freqs)';
response = interp1([f_hz; fs/2], [amplitude; 0], grid_hz, 'linear');
impulse = real(ifft([response; response(end-1:-1:2)]));
half = (n_taps - 1) / 2;
indices = mod((-half:half)', numel(impulse)) + 1;
window = 0.5 - 0.5*cos(2*pi*(0:n_taps-1)'/(n_taps-1));
taps = impulse(indices) .* window;
taps = taps * (rms_v / norm(taps));
end
