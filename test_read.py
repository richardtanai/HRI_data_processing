import rosbag2_py
import rclpy
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import sys

def test_bag(path):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    
    type_map = {}
    for topic_meta in reader.get_all_topics_and_types():
        type_map[topic_meta.name] = topic_meta.type
    
    found_depth = False
    while reader.has_next() and not found_depth:
        topic, data, t = reader.read_next()
        if topic == '/camera/camera/aligned_depth_to_color/image_raw/compressedDepth':
            msg_type = get_message(type_map[topic])
            msg = deserialize_message(data, msg_type)
            print("Depth format:", msg.format)
            print("Depth data len:", len(msg.data))
            print("First 20 bytes:", bytes(msg.data[:20]))
            found_depth = True

if __name__ == '__main__':
    test_bag('recordings/ff25_2026_02_24-18_29_40')
