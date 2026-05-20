import rosbag2_py
import numpy as np
import cv2
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation

def extract(path):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    
    type_map = {m.name: m.type for m in reader.get_all_topics_and_types()}
    
    transforms = {}
    K = None
    depth_image = None
    
    while reader.has_next():
        topic, msg_data, t = reader.read_next()
        if topic == '/camera/camera/color/camera_info' and K is None:
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(msg_data, msg_type)
            K = np.array(msg.k).reshape(3,3)
            
        elif topic in ['/tf', '/tf_static']:
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(msg_data, msg_type)
            for transform in msg.transforms:
                parent = transform.header.frame_id
                child = transform.child_frame_id
                tr = transform.transform.translation
                rot = transform.transform.rotation
                transforms[f'{parent}->{child}'] = (tr.x, tr.y, tr.z, rot.x, rot.y, rot.z, rot.w)
                
        elif topic == '/camera/camera/aligned_depth_to_color/image_raw/compressedDepth' and depth_image is None:
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(msg_data, msg_type)
            header_size = 12
            np_arr = np.frombuffer(msg.data[header_size:], np.uint8)
            depth_image = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            
        if K is not None and depth_image is not None and 'base_link->camera_link' in transforms:
            break

    print("K matrix:", K)
    print("Depth center value:", depth_image[240, 320])
    print("Base to camera_link:", transforms['base_link->camera_link'])
    print("Camera link to color:", transforms['camera_link->camera_color_frame'])
    print("Color to optical:", transforms['camera_color_frame->camera_color_optical_frame'])

if __name__ == '__main__':
    extract('recordings/ff25_2026_02_24-18_29_40')
