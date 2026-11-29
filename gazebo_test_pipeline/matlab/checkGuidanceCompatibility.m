function report = checkGuidanceCompatibility(modelPath)
%CHECKGUIDANCECOMPATIBILITY Lightweight compute-node check before the GPU jobs.
arguments
    modelPath (1,1) string = "results/map_temporal_exports/1365f14332f75a454137/model.mat"
end
projectRoot=string(fileparts(fileparts(fileparts(mfilename('fullpath')))));
addpath(fullfile(projectRoot,'src'));
if ~java.io.File(modelPath).isAbsolute(), modelPath=fullfile(projectRoot,modelPath); end
fprintf('MATLAB release: %s\n',version('-release'));
assert(isfile(modelPath),'ARES:MissingModel','Missing frozen model: %s',modelPath);
follower=createGuidanceFollower();
[point,course,yaw,flag,status]=follower([0;0;-7;0],[0 0 -7;30 35 -7],5);
assert(isequal(size(point),[3 1]) && all(isfinite([point(:);course;yaw;double(flag);double(status)])), ...
    'ARES:FollowerCompatibility','Unexpected follower outputs on this release.');
q=eul2quat([0 0 0],'ZYX');
assert(isequal(size(q),[1 4]),'ARES:QuaternionCompatibility','Unexpected quaternion conversion.');
parity=ares.mapTemporal.validateArtifact(modelPath);
report=struct('MatlabRelease',string(version('-release')),'FollowerClass',string(class(follower)), ...
    'ExplicitYawInterpolationProperty',isprop(follower,'InterpolateYaw'), ...
    'MaximumModelErrorM',parity.MaximumErrorM,'ModelSha256',parity.ModelSha256,'Passed',parity.Passed);
fprintf('%s\n',jsonencode(report,PrettyPrint=true));
fprintf('PASS: follower interface and frozen-model inference. Run the Gazebo smoke jobs next.\n');
end
