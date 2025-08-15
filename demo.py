import time
import numpy as np
from scipy.spatial.transform import Rotation as SciR
import ikfastpy

# Initialize kinematics for UR5 robot arm
ur5_kin = ikfastpy.PyKinematics()
n_joints = ur5_kin.getDOF()

# joint limits (ec66_description.urdf)
# lower_limits = [-6.2832, -6.2832, -2.7925, -6.2832, -6.2832, -6.2832]
# upper_limits = [6.2832, 6.2832, 2.7925, 6.2832, 6.2832, 6.2832]

# joint limits (panda_arm.urdf)
lower_limits = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
upper_limits = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]

joint_angles = np.random.uniform(lower_limits, upper_limits).tolist()

# Test forward kinematics: get end effector pose from joint angles
print("\nTesting forward kinematics:\n")
print("Joint angles:")
print(joint_angles)
ee_pose = ur5_kin.forward(joint_angles)
ee_pose = np.asarray(ee_pose).reshape(3,4) # 3x4 rigid transformation matrix
ee_pos_quat = np.concatenate((ee_pose[:3, 3], SciR.from_matrix(ee_pose[:3, :3]).as_quat()[[3, 0, 1, 2]]))
print("\nEnd effector pose:")
print(ee_pos_quat)
print("\n-----------------------------")

# Test inverse kinematics: get joint angles from end effector pose
print("\nTesting inverse kinematics:\n")
t_start = time.time()
joint_configs = []
# joint_configs = ur5_kin.inverse(ee_pos_quat.reshape(-1).tolist(), [joint_angles[1]])

# find all IK solutions
for free_joint in np.linspace(lower_limits[1], upper_limits[1], 100):
    try:
        configs = ur5_kin.inverse(ee_pos_quat.reshape(-1).tolist(), [free_joint])
    except:
        continue
    joint_configs += configs

duration = time.time() - t_start

n_solutions = int(len(joint_configs)/n_joints)
print("%d solutions found in milliseconds: %f" % (n_solutions, duration * 1000))
joint_configs = np.asarray(joint_configs).reshape(n_solutions,n_joints)
pred_ee_pose = np.zeros((n_solutions, 3, 4))
for i, joint_config in enumerate(joint_configs):
    # print(joint_config)
    pred_ee_pose[i] = np.array(ur5_kin.forward(joint_config)).reshape(3, 4)

# compute pose and orientation error
pos_error = np.linalg.norm(pred_ee_pose[:, :3, 3] - ee_pose[:3, 3], axis=1)
ori_error = np.linalg.norm(pred_ee_pose[:, :3, :3] - ee_pose[:3, :3], axis=(1, 2))
print("\nPosition error (m) | min: %f, max: %f" % (np.min(pos_error), np.max(pos_error)))
print("Orientation error (rad) | min: %f, max: %f" % (np.min(ori_error), np.max(ori_error)))


# Check cycle-consistency of forward and inverse kinematics
assert(np.any([np.sum(np.abs(joint_config-np.asarray(joint_angles))) < 1e-4 for joint_config in joint_configs]))
print("\nTest passed!")