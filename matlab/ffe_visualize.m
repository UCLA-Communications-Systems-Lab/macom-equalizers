% Magnitude response of the FFE at the best offset of each receiver, and of
% the symbol-spaced channel seen at that offset (dashed, same color).
% Weights come from results/ffe_best_offsets/*.csv (written by
% ffe_export_weights.m). Run from the matlab/ folder.

close all; clear; clc;

baudGHz = 200;                                       % symbol rate (UI = 5 ps)
Tsymbol = 1/baudGHz;
sps     = 32;                                        % channel samples per symbol
nPts    = 2048;                                      % plot points, 0 .. Nyquist
zfleTaps = 20;                                       % ZF-LE stem plot: middle taps to show (<= 41)
files = dir(fullfile('..', 'results', 'ffe_best_offsets', 'ffe_*.csv'));
fGHz  = linspace(0, baudGHz/2, nPts).';              % 0 .. 100 GHz
omega = 2*pi * fGHz * Tsymbol;                       % rad per symbol, 0 .. pi

% Channel: one held UI through the 320-tap channel, sampled once per UI.
h = readtable(fullfile('..', 'info_bits', 'channel_0p15625ps_320taps.csv')).tap;
p = conv(ones(sps, 1), h);

figure; hold on;
for i = 1:numel(files)
    name   = erase(files(i).name, {'ffe_', '.csv'});
    offset = sscanf(regexp(name, 'offset\d+', 'match', 'once'), 'offset%d');

    T = readtable(fullfile(files(i).folder, files(i).name));
    w = T.tap / sum(T.tap);                          % normalize: DC gain sum(w) = 1 (0 dB)
    H = exp(-1j * omega * T.lag.') * w;              % DTFT of the FFE taps

    f  = p(mod(offset, sps) + 1 : sps : end);        % channel taps at this offset
    Hc = exp(-1j * omega * (0:numel(f)-1)) * f;      % DTFT of the channel taps

    hw = plot(fGHz, 20*log10(abs(H)), 'LineWidth', 1.5, ...
        'DisplayName', ['FFE ' strrep(name, '_', '-')]);
    plot(fGHz, 20*log10(abs(Hc)), '--', 'Color', hw.Color, 'LineWidth', 1.2, ...
        'DisplayName', sprintf('channel, offset %d', offset));
end
grid on; box on;
xlabel('frequency (GHz)'); ylabel('magnitude (dB)');
title('FFE (normalized to 0 dB at DC) and channel at the best offset');
legend('Location', 'northwest');

% FFE taps, one panel per receiver (saved weights, not normalized).
figure;
tiledlayout(numel(files), 1, 'TileSpacing', 'compact');
for i = 1:numel(files)
    name = strrep(erase(files(i).name, {'ffe_', '.csv'}), '_', '-');
    T = readtable(fullfile(files(i).folder, files(i).name));
    if startsWith(name, 'zf-le')                     % keep only the middle zfleTaps taps
        T = T(floor((height(T) - zfleTaps)/2) + (1:zfleTaps), :);
    end
    nexttile;
    stem(T.lag, T.tap, 'filled', 'MarkerSize', 3);
    grid on; box on;
    xlabel('tap lag (UI)'); ylabel('tap value');
    title(sprintf('FFE %s (%d taps)', name, height(T)));
    s = sum(T.tap);
    fprintf("tap sum: %.3f\n", s);
end
