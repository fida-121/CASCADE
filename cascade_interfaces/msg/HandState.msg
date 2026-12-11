# Persistent hand tracking identifier
uint32 tracking_id

# Hand classification
string handedness
float32 handedness_confidence

# Metric 3D landmarks
geometry_msgs/Point[21] landmarks
bool[21] landmark_valid

# Palm centre in metres
geometry_msgs/Point palm_center
bool palm_valid

# Palm velocity in metres per second
geometry_msgs/Vector3 palm_velocity
bool velocity_valid
