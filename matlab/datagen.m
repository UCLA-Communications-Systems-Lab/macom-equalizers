function [y, xZoh, h] = datagen(pattern)
% DATAGEN  Shaped PRBS data: zero-order hold, then the SerDes impulse response.
%   [y, xZoh, h] = datagen(pattern)
%   pattern : 'PRBS9Q' (511 symbols, default) or 'PRBS13Q' (8191 symbols)
%   y       : one PRBS period held for 32 samples/symbol and linearly
%             convolved with info_bits/serdes_impulse_response.csv
%             (numel(xZoh) + 63 samples, dt = 5/32 ps)
%   xZoh    : the zero-order-hold waveform before shaping
%   h       : the 64 impulse response taps (assumed at 32 samples/symbol)
% Called with no outputs, it plots the first 40 UI (upper: zero-order hold,
% lower: shaped), plots |H|, and saves y to info_bits/<pattern>_shaped.csv.
% Example: y = datagen('PRBS13Q');

sps     = 32;                                        % samples per symbol
baudGHz = 200;                                       % symbol rate (UI = 5 ps)
if nargin < 1, pattern = 'PRBS9Q'; end

switch upper(pattern)
    case 'PRBS9Q',  file = 'PRBS9Q_GreyCoded_511.csv';
    case 'PRBS13Q', file = 'PRBS13Q_GreyCoded_8191.csv';
    otherwise, error('pattern must be ''PRBS9Q'' or ''PRBS13Q''.');
end
infoDir = fullfile(fileparts(mfilename('fullpath')), '..', 'info_bits');

symbols = readmatrix(fullfile(infoDir, file));
h       = readmatrix(fullfile(infoDir, 'serdes_impulse_response.csv'));
h       = h(:);
xZoh    = repelem(symbols(:), sps);                  % zero-order hold
y       = conv(xZoh, h);                             % linear convolution, +63 samples

if nargout == 0
    writematrix(y, fullfile(infoDir, [lower(pattern) '_shaped.csv']));

    nShow = 40 * sps;                                % first 40 UI
    tUI   = (0:nShow-1).' / sps;
    figure;
    tiledlayout(2, 1, 'TileSpacing', 'compact');
    nexttile;
    plot(tUI, xZoh(1:nShow), 'LineWidth', 1.2);
    grid on; box on;
    ylabel('amplitude');
    title(sprintf('%s, zero-order hold (%d samples/symbol)', upper(pattern), sps));
    nexttile;
    plot(tUI, y(1:nShow), 'LineWidth', 1.2);
    grid on; box on;
    xlabel('time (UI)'); ylabel('amplitude');
    title(sprintf('Shaped by serdes\\_impulse\\_response (%d taps)', numel(h)));

    fsGHz = sps * baudGHz;                           % tap rate, 6400 GHz
    fGHz  = linspace(0, fsGHz/2, 4096).';            % 0 .. 3200 GHz
    H     = exp(-1j * 2*pi * fGHz/fsGHz * (0:numel(h)-1)) * h;   % DTFT of the taps
    figure;
    plot(fGHz, 20*log10(abs(H)), 'LineWidth', 1.2);
    xline(baudGHz/2, '--', 'symbol-rate Nyquist (100 GHz)');
    grid on; box on;
    xlabel('frequency (GHz)'); ylabel('|H| (dB)');
    xlim([0, 110]);
    title(sprintf('serdes\\_impulse\\_response, fs = %g GHz', fsGHz));
    clear y xZoh h
end
end
