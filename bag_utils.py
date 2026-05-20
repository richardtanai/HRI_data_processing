import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import numpy as np

class SlimBagData:
    def __init__(self):
        self.start_time = None
        self.tf_z_t = []
        self.tf_z_v = []
        self.led_logs = []

def load_bag_fast(path):
    print(f"Fast loading bag: {path}...")
    data = SlimBagData()
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    
    type_map = {}
    for topic_meta in reader.get_all_topics_and_types():
        type_map[topic_meta.name] = topic_meta.type
        
    while reader.has_next():
        topic, msg_data, t = reader.read_next()
        if data.start_time is None:
            data.start_time = t
            
        if topic == '/tf':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(msg_data, msg_type)
            for transform in msg.transforms:
                if transform.header.frame_id == 'base' and transform.child_frame_id == 'tool0_controller':
                    data.tf_z_t.append(t)
                    data.tf_z_v.append(transform.transform.translation.z)
        elif topic == '/arduino/led_color_status':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(msg_data, msg_type)
            data.led_logs.append((t, msg.data))
            
    print("Fast bag loading complete.")
    return data
