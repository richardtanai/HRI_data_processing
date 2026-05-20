import rosbag2_py
import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation

def get_T(transforms, edge):
    tr_and_rot = transforms[edge]
    r = Rotation.from_quat([tr_and_rot[3], tr_and_rot[4], tr_and_rot[5], tr_and_rot[6]])
    T = np.eye(4)
    T[:3,:3] = r.as_matrix()
    T[:3, 3] = [tr_and_rot[0], tr_and_rot[1], tr_and_rot[2]]
    return T

def extract(path):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    type_map = {m.name: m.type for m in reader.get_all_topics_and_types()}
    transforms = {}
    while reader.has_next():
        topic, msg_data, t = reader.read_next()
        if topic in ['/tf', '/tf_static']:
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(msg_data, msg_type)
            for transform in msg.transforms:
                parent = transform.header.frame_id
                child = transform.child_frame_id
                tr = transform.transform.translation
                rot = transform.transform.rotation
                transforms[f'{parent}->{child}'] = (tr.x, tr.y, tr.z, rot.x, rot.y, rot.z, rot.w)
        if 'base_link->camera_link' in transforms and 'base_link->base' in transforms:
            break

    try:
        T_opt_color = np.linalg.inv(get_T(transforms, 'camera_color_frame->camera_color_optical_frame'))
    except KeyError:
        T_opt_color = get_T(transforms, 'camera_color_frame->camera_color_optical_frame')
        # Wait, if child is optical, parent is color, so T_color_opt goes from Opt to Color
        T_color_to_opt = get_T(transforms, 'camera_color_frame->camera_color_optical_frame')

    T_base_link_base = get_T(transforms, 'base_link->base')
    T_base_link_cam = get_T(transforms, 'base_link->camera_link')
    T_cam_color = get_T(transforms, 'camera_link->camera_color_frame')
    T_color_opt = get_T(transforms, 'camera_color_frame->camera_color_optical_frame')
    
    # P_base_link = T_base_link_base * P_base  => P_base = inv(T) * P_base_link
    T_base_to_baselink = np.linalg.inv(T_base_link_base)
    
    T_opt_to_base = T_base_to_baselink @ T_base_link_cam @ T_cam_color @ T_color_opt
    
    print("Matrix opt_to_base:")
    print(repr(T_opt_to_base))

if __name__ == '__main__':
    extract('recordings/ff25_2026_02_24-18_29_40')
