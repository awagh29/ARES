function follower = createGuidanceFollower()
%CREATEGUIDANCEFOLLOWER Keep bridge settings compatible with R2025b/R2026a.
% Before R2026a yaw interpolation was always enabled; do not pass the new
% InterpolateYaw property to older toolbox releases.
follower = uav.sluav.internal.system.WaypointFollower( ...
    'UAVType', 'multirotor', 'StartFrom', 'first', 'TransitionRadiusSource', 'internal', ...
    'TransitionRadius', .1, 'MinLookaheadDistance', .2, 'HoverAtLastWaypoint', true, ...
    'YawInput', false, 'ShowStatusOutput', true);
if isprop(follower, 'InterpolateYaw')
    follower.InterpolateYaw = true;
end
end
