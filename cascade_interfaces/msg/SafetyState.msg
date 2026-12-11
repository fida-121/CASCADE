# Safety state constants
uint8 FAULT=0
uint8 NORMAL=1
uint8 SLOW=2
uint8 STOP=3

std_msgs/Header header

uint8 state

# Motion authorization
bool motion_allowed
float32 velocity_scale

# Estimated minimum separation in metres
float32 minimum_distance
bool distance_valid

# Closest robot link and human hand
string closest_robot_link
uint32 closest_hand_id

# State explanation
string reason
