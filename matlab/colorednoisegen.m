function n = colorednoisegen(N, Q, seed)
% COLOREDNOISEGEN  Colored Gaussian noise at one sample per symbol, set by Q.
%   n = colorednoisegen(N, Q, seed)
%   Same interface as awgnnoisegen. Wraps generate_shaped_noise.m: colored
%   noise at 32 samples/UI (6.4 THz; spectrum peaking near 80 GHz, zero above
%   ~152 GHz), RMS sigma = (1/6)/Q, then sampled once per UI. Sampling keeps
%   the variance sigma^2; the spectrum above 100 GHz folds into 0..100 GHz.
%   N    : number of symbol-rate samples
%   Q    : Q factor; sigma = (1/6)/Q (repo convention)
%   seed : seed of the noise stream (default 1). The same seed gives the same
%          white draws at every Q; the shaping filter scales with sigma, so
%          the noise is only scaled between Q points.
% Called with no outputs (or no inputs: N = 1e5, Q = 4), it prints the
% measured vs target std and plots the symbol-rate PSD.

if nargin < 1, N = 1e5; end
if nargin < 2, Q = 4; end
if nargin < 3, seed = 1; end

sps   = 32;                                          % samples per symbol
fs    = 6.4e12;                                      % 32 x 200 GBd
nTaps = 2047;                                        % fixed, so the spectrum does not depend on N
sigma = (1/6) / Q;

n32 = generate_shaped_noise(N * sps, sigma, seed, fs, nTaps);
n   = n32(1 : sps : end);                            % one sample per UI (stationary: any phase)

if nargout == 0
    fprintf('colorednoisegen: N = %d, Q = %g, target sigma %.5f, measured %.5f (%+.2f%%)\n', ...
        N, Q, sigma, std(n), 100 * (std(n) / sigma - 1));
    % Averaged periodogram at the symbol rate (200 GHz), 0 .. 100 GHz.
    nSeg = 1024;
    segs = reshape(n(1 : floor(N/nSeg)*nSeg), nSeg, []);
    psd  = mean(abs(fft(segs)).^2, 2) / nSeg;        % mean = variance (Parseval)
    fGHz = (0:nSeg/2) * 200 / nSeg;
    figure;
    plot(fGHz, 10*log10(psd(1:nSeg/2+1) / sigma^2), 'LineWidth', 1.2, 'DisplayName', 'colored');
    hold on;
    yline(0, '--', 'DisplayName', 'white, same variance');
    grid on; box on;
    xlabel('frequency (GHz)'); ylabel('PSD / \sigma^2 (dB)');
    title(sprintf('Colored noise at 1 sample/UI, Q = %g', Q));
    legend('Location', 'best');
    clear n
end
end
