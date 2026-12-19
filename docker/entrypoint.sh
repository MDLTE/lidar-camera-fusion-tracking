#!/bin/bash
# Load ROS 2 and, once it has been built, the project workspace.
source /opt/ros/jazzy/setup.bash
if [ -f /ws/install/setup.bash ]; then
  source /ws/install/setup.bash
fi

# When sourced from .bashrc there is no command to run.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  exec "$@"
fi
