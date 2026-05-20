import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

def check_tf(path):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    
    type_map = {}
    for topic_meta in reader.get_all_topics_and_types():
        type_map[topic_meta.name] = topic_meta.type
        
    frames = set()
    
    count = 0
    while reader.has_next() and count < 1000:
        topic, msg_data, t = reader.read_next()
        if topic == '/tf' or topic == '/tf_static':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(msg_data, msg_type)
            for transform in msg.transforms:
                parent = transform.header.frame_id
                child = transform.child_frame_id
                frames.add(f"{parent} -> {child}")
            count += 1
            
    for f in frames:
        print(f)

if __name__ == '__main__':
    check_tf('recordings/ff25_2026_02_24-18_29_40')
