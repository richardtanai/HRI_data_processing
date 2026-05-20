import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

def check_joints(path):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    
    type_map = {}
    for topic_meta in reader.get_all_topics_and_types():
        type_map[topic_meta.name] = topic_meta.type
        
    while reader.has_next():
        topic, msg_data, t = reader.read_next()
        if topic == '/joint_states':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(msg_data, msg_type)
            print("Joints:", msg.name)
            print("Positions:", msg.position)
            break

if __name__ == '__main__':
    check_joints('recordings/ff25_2026_02_24-18_29_40')
