function project_s2(root, tools, outroot, verify_only)
% Run inside the private S2 subset with the licensed HumanEva v1.1 beta tools.
% Frame convention: he_dataset.m Validate S2 / Walking 1 (6:438).
% Sync calculation mirrors @sync_stream/sync_stream without the dxAvi code.
  if nargin<3, outroot=root; end
  if nargin<4, verify_only=false; end
  addpath(tools);
  for name = {'TOOLBOX_common','TOOLBOX_readc3d','TOOLBOX_calib'}
    addpath(fullfile(tools,name{1}));
  end
  subject = fullfile(root,'S2');
  cameras = {'C1','C2','C3','BW1','BW2','BW3','BW4'};
  ofs = zeros(7,3);
  for i=1:7
    f = fullfile(subject,'Sync_Data',sprintf('Walking_1_(%s).ofs',cameras{i}));
    [ofs(i,1),ofs(i,2),ofs(i,3)] = ReadStreamOffset(f);
  end
  offsets = ofs(:,1) + (ofs(1,2)-ofs(:,2))./ofs(:,3);
  rate = mean(ofs(:,3));
  base = ofs(1,2) - (min(offsets)-1)*rate;
  offsets = offsets-min(offsets)+1;
  if base < 1
    offsets = offsets+(1-base)/rate;
    base = 1;
  end
  sync1 = round(offsets);
  assert(isequal(sync1(1:3)',[115,115,114]));
  fprintf('sync1 = %d %d %d, mocap start %.12f, rate %.12f\n',sync1(1:3),base,rate);
  mocap = fullfile(subject,'Mocap_Data');
  stream = mocap_stream(fullfile(mocap,'Walking_1.c3d'),fullfile(mocap,'Static.c3d'), ...
                        fullfile(mocap,'S2.mp'),base,rate);
  % With one immutable walking stream, every marker lookup is constant.
  % Cache answers of the original function in a temporary path after the
  % static calibration stream has been fully consumed.
  if ~verify_only && exist('OCTAVE_VERSION','builtin')
    warning('off','Octave:possible-matlab-short-circuit-operator');
    folder = tempname();
    mkdir(folder);
    cleanup = onCleanup(@() remove_temp(folder));
    [~,name,ext] = fileparts(which('MarkerName2MarkerId'));
    lookup = fileread(which(name));
    first = find(lookup==char(10),1);
    f = fopen(fullfile(folder,[name ext]),'w');
    fprintf(f,'%s',lookup(1:first));
    fprintf(f,'persistent memo; if isfield(memo,markerName), marker_id = memo.(markerName); return; end\n');
    fprintf(f,'%s',lookup(first+1:end));
    fprintf(f,'\nmemo.(markerName) = marker_id;\n');
    fclose(f);
    addpath(folder,'-begin');
    clear MarkerName2MarkerId
  end
  frames1 = (6:438)';
  mocap1 = base + (frames1-1)*rate;
  video0 = frames1-1 + sync1(1:3)'-1;
  poses_3d = nan(length(frames1),15,3);
  poses_2d = nan(3,length(frames1),15,2);
  valid = false(length(frames1),1);
  rows = 1:length(frames1);
  if verify_only, rows=[1,151,300]; end
  for i=rows
    [stream,pose,ok] = cur_frame(stream, frames1(i), 'body_pose');
    if ~ok
      continue
    end
    valid(i)=true;
    poses_3d(i,:,:) = extract15(pose);
    for c=1:3
      cal = fullfile(subject,'Calibration_Data',[cameras{c},'.cal']);
      poses_2d(c,i,:,:) = extract15(project2d(pose,cal));
    end
    if mod(i,50)==0
      fprintf('Row %d / %d\n',i,length(frames1));
    end
  end
  out = fullfile(outroot,'converted_15j','Validate','S2');
  if verify_only
    saved=load(fullfile(out,'Walking_1.mat'));
    assert(isequal(saved.poses_2d(:,rows,:,:),poses_2d(:,rows,:,:)));
    assert(isequal(saved.poses_3d(rows,:,:),poses_3d(rows,:,:)));
    fprintf('PASS uncached reference check, rows 1, 151 and 300, all three cameras.\n');
    return
  end
  if ~exist(out,'dir'), mkdir(out); end
  save(fullfile(out,'Walking_1.mat'),'poses_3d','poses_2d','frames1','mocap1', ...
       'video0','valid','ofs','offsets','sync1','rate','base','-v7');
  fprintf('%d valid / %d planned\n',sum(valid),length(valid));
end

function xy = extract15(p)
% Project segment endpoints first, then average each pair of joint endpoints.
  s = struct(p);
  xy = [s.torsoDistal(:), (s.torsoProximal(:)+s.headProximal(:))/2];
  for part = {'LArm','RArm','LLeg','RLeg'}
    u = ['upper',part{1}]; l = ['lower',part{1}];
    a=s.([u,'Proximal']); b=s.([u,'Distal']);
    c=s.([l,'Proximal']); d=s.([l,'Distal']);
    xy = [xy,a(:),(b(:)+c(:))/2,d(:)];
  end
  xy = [xy,s.headDistal(:)]';
end

function remove_temp(folder)
  rmpath(folder);
  clear MarkerName2MarkerId
  delete(fullfile(folder,'MarkerName2MarkerId.m'));
  rmdir(folder);
end
