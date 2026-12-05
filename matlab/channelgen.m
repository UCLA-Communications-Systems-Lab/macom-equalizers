function [h, fcGHz] = channelgen(f6dBGHz, order, nUI)
% CHANNELGEN  Analog Butterworth channel with 6 dB loss at a chosen frequency.
%   [h, fcGHz] = channelgen(f6dBGHz, order, nUI)
%   f6dBGHz : frequency (GHz) where |H| = -6 dB
%   order   : Butterworth order
%   nUI     : impulse response length kept and shown, in UI (default 10,
%             i.e. 10*32 = 320 taps)
%   h       : first nUI*32 impulse response taps at 32 samples/symbol
%             (dt = 5/32 ps, fs = 6.4 THz), DC gain sum(h) = 1, same grid as
%             datagen.m
%   fcGHz   : the -3 dB cutoff that gives -6 dB at f6dBGHz
% Called with no outputs, it plots |H| and the impulse response.
% Example: h = channelgen(100, 4); then use h in place of the CSV in datagen.m.

sps     = 32;                                        % samples per symbol
baudGHz = 200;                                       % symbol rate (UI = 5 ps)
fsGHz   = sps * baudGHz;                             % tap rate, 6400 GHz
lossDb  = 6;
if nargin < 3, nUI = 10; end

% |H|^2 = 1 / (1 + (f/fc)^(2N)) equals -lossDb at f6dBGHz.
fcGHz = f6dBGHz / (10^(lossDb/10) - 1)^(1/(2*order));

% Analog Butterworth: N poles on the left half of a circle of radius wc.
k     = (1:order).';
poles = exp(1j * pi * (2*k + order - 1) / (2*order));   % normalized, wc = 1
Hs    = @(fGHz) 1 ./ prod(1j * fGHz(:).' / fcGHz - poles, 1);   % H(0) = 1

% Impulse response from partial fractions: h(t) = wc * sum_k r_k exp(p_k wc t),
% sampled every dt (impulse invariance), so it is exactly causal.
wc    = 2*pi * fcGHz;                                % rad/ns
dt    = 1 / fsGHz;                                   % ns
r     = zeros(order, 1);                             % residues (normalized)
for i = 1:order
    r(i) = 1 / prod(poles(i) - poles([1:i-1, i+1:end]));
end
nTaps = nUI * sps;                                   % keep the first nUI UIs
t     = (0:nTaps-1) * dt;
h     = real(wc * exp(wc * t(:) * poles.') * r) * dt;
h     = h / sum(h);                                  % DC gain exactly 1 after truncation

if nargout == 0
    figure;
    tiledlayout(2, 1, 'TileSpacing', 'compact');
    nexttile;
    fGHz = linspace(0, 3*f6dBGHz, 2048);
    hold on;
    Hk = exp(-1j * 2*pi * fGHz(:) / fsGHz * (0:numel(h)-1)) * h;   % DTFT of kept taps
    plot(fGHz, 20*log10(abs(Hs(fGHz))), '--', 'LineWidth', 1.2, 'DisplayName', 'analog Butterworth');
    plot(fGHz, 20*log10(abs(Hk)), 'LineWidth', 1.2, ...
        'DisplayName', sprintf('first %d UI of taps', nUI));
    legend('Location', 'southwest', 'AutoUpdate', 'off');
    xline(f6dBGHz, '--', sprintf('%g GHz', f6dBGHz));
    yline(-lossDb, '--', sprintf('-%g dB', lossDb));
    grid on; box on;
    xlabel('frequency (GHz)'); ylabel('|H| (dB)');
    title(sprintf('Butterworth order %d, -6 dB at %g GHz (f_c = %.2f GHz)', ...
        order, f6dBGHz, fcGHz));
    nexttile;
    plot((0:numel(h)-1) / sps, h, 'LineWidth', 1.2);
    grid on; box on;
    xlabel('time (UI)'); ylabel('tap value');
    title(sprintf('Impulse response, first %d UI = %d taps at %d samples/UI', nUI, numel(h), sps));
    clear h fcGHz
end
end
