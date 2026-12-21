% HDR-VDP-3 Paper Reproduction: Official Reference Exporter for Quality Task
% Follows hdr_video_pq_eotf.m preprocessing protocol (Section 6 of the paper)
% Usage: octave-cli --no-gui --no-window-system -q export_quality_reference.m
%
% Inputs (command-line args or edit below):
%   args{1} = clean official HDR-VDP-3 v3.0.7 root directory
%   args{2} = reference frame PNG (uint16, BT.2020, PQ encoded)
%   args{3} = test frame PNG (uint16, BT.2020, PQ encoded)
%   args{4} = fresh output directory
%   args{5} = pixels per degree (e.g., 62.729130063099447)
%
% Outputs: Q.f64, Q_JOD.f64, P_map.f64, C_map.f64, P_det.f64, S_max.f64, C_max.f64
% Layout: planar row-major little-endian, matching GPU export format.

args = argv();
assert(numel(args) == 5, 'Usage: export_quality_reference.m <official_root> <reference.png> <test.png> <out_dir> <ppd>');

official = canonicalize_file_name(args{1});
out = args{4};
ppd = str2double(args{5});
assert(isfinite(ppd) && ppd >= 26 && ppd <= 256);
% Output directory may already exist for redirected logs.
if ~exist(out, 'dir')
    assert(mkdir(out));
end
diary(fullfile(out, 'reference.log'));

addpath(genpath(official));
addpath(fullfile(official, 'utils'));
addpath(fullfile(official, 'data'));
addpath(fullfile(official, 'examples'));
pkg load image;
pkg load statistics;
addpath(getenv('MAP_MEX'), '-begin');

fprintf('HDRVDP3_SOURCE=%s\n', which('hdrvdp3'));
fprintf('FFT_SOURCE=%s\n', which('fast_conv_fft'));
fprintf('GAUSSIAN_SOURCE=%s\n', which('gaussian_columns'));

assert(strcmp(
    canonicalize_file_name(which('hdrvdp3')),
    canonicalize_file_name(fullfile(official, 'hdrvdp3.m'))
));

fft_source = canonicalize_file_name(which('fast_conv_fft'));
assert(strncmpi(
    fft_source,
    [canonicalize_file_name(official) filesep],
    length(canonicalize_file_name(official)) + 1
));

assert(isempty(strfind(
    fileread(fft_source),
    'capture_dir'
)));

assert(strcmp(
    canonicalize_file_name(which('gaussian_columns')),
    canonicalize_file_name(fullfile(getenv('MAP_MEX'), 'gaussian_columns.mex'))
));

fprintf('REFERENCE_FUNCTION_RESOLUTION_PASS\n');

assert(strcmp(hash('sha256', fileread(fullfile(official, 'hdrvdp3.m'))), ...
    '0f9f267f68b042c167ef03f41daaf07388ae192ab30f81b243766863f9a5402a'));

images = cell(1, 2);
entries = struct([]);
ambient = 200 * 0.005 / pi;
peak = 2000;

tic;
for k = 1:2
    raw = imread(args{k + 1});
    assert(isa(raw, 'uint16') && size(raw, 3) == 3);
    if k == 1
        target = [size(raw, 1), size(raw, 2)];
        name = 'reference';
    else
        name = 'test';
    end
    unit = im2single(raw);
    if k == 2
        unit = min(max(imresize(unit, target, 'bicubic'), 0), 1);
    end
    % Inverse PQ EOTF + reflected ambient light + clamp to peak luminance
    luminance = min(pq2lin(unit) + ambient, peak + ambient);
    assert(isa(unit, 'single') && isa(luminance, 'single') && all(isfinite(luminance(:))));
    % Planar row-major little-endian, matching GPU export layout
    row_major = permute(luminance, [2, 1, 3]);
    bytes = typecast(row_major(:), 'uint8');
    entry = struct('name', name, 'source_sha256', hash('sha256', fileread(args{k + 1})), ...
        'linear_sha256', hash('sha256', char(bytes(:).')), 'unit_class', class(unit), ...
        'linear_class', class(luminance), 'minimum', double(min(luminance(:))), ...
        'maximum', double(max(luminance(:))), 'values', numel(luminance));
    entries(k) = entry;
    images{k} = luminance;
    clear raw unit luminance row_major bytes entry;
end
preprocessing_seconds = toc;

fftw('threads', 3);
fftw('planner', 'estimate');
fftw('swisdom', '');
fftw('dwisdom', '');

options = {'quiet', true, 'use_gpu', false};

% Quality task — identical parameters to side-by-side per hdrvdp_parse_options.m
fprintf('\n===== TASK: quality =====\n');
tic;
res = hdrvdp3('quality', images{2}, images{1}, ...
    'rgb-bt.2020', ppd, options);
elapsed = toc;

% Export scalar fields
scalar_fields = {'Q', 'Q_JOD', 'P_det', 'S_max', 'C_max'};
for k = 1:numel(scalar_fields)
    name = scalar_fields{k};
    assert(isfield(res, name), ['Missing quality field: ' name]);
    v = double(res.(name));
    assert(isscalar(v) && isfinite(v), ['Non-scalar or non-finite: ' name]);
    filename = [name '.f64'];
    f = fopen(fullfile(out, filename), 'wb', 'ieee-le');
    assert(f >= 0);
    fwrite(f, v, 'double');
    fclose(f);
    fprintf('%s = %.17g\n', name, v);
end

% Export map fields
map_fields = {'P_map', 'C_map'};
for k = 1:numel(map_fields)
    name = map_fields{k};
    assert(isfield(res, name), ['Missing quality field: ' name]);
    v = double(res.(name));
    assert(all(isfinite(v(:))), ['Non-finite: ' name]);
    filename = [name '.f64'];
    f = fopen(fullfile(out, filename), 'wb', 'ieee-le');
    assert(f >= 0);
    order = [2, 1, 3:ndims(v)];
    count = fwrite(f, permute(v, order), 'double');
    fclose(f);
    assert(count == numel(v));
    fprintf('%s: %s, %d values\n', name, class(v), numel(v));
end

% Metadata
meta = struct();
meta.task = 'quality';
meta.ppd = ppd;
meta.elapsed_seconds = elapsed;
meta.fields = struct();
meta.width = target(2);
meta.height = target(1);
meta.P_map_size = size(res.P_map);
meta.C_map_size = size(res.C_map);
meta.inputs = entries;
meta.preprocessing_seconds = preprocessing_seconds;

f = fopen(fullfile(out, 'metadata.json'), 'wt');
assert(f >= 0);
fprintf(f, '%s\n', jsonencode(meta));
fclose(f);

fprintf('\nQUALITY REFERENCE EXPORT COMPLETE\n');
diary off;
