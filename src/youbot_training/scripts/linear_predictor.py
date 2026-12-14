#!/usr/bin/env python3

import math

import rospy
import tf2_geometry_msgs  # Registers PointStamped conversions with tf2.
import tf2_ros
from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped
from nav_msgs.msg import Path


class LinearPredictor:
    def __init__(self):
        rospy.init_node("linear_predictor")

        self.fixed_frame = rospy.get_param("~fixed_frame", "youbot/odom").lstrip("/")
        self.prediction_horizon = float(rospy.get_param("~prediction_horizon", 3.0))
        self.prediction_step = float(rospy.get_param("~prediction_step", 0.2))
        self.velocity_alpha = float(rospy.get_param("~velocity_alpha", 0.3))
        self.min_dt = float(rospy.get_param("~min_dt", 1.0e-4))
        input_topic = rospy.get_param("~input_topic", "/tracked_object/position")

        if not all(math.isfinite(v) for v in (self.prediction_horizon, self.prediction_step, self.velocity_alpha, self.min_dt)):
            raise ValueError("Параметры предиктора должны быть конечными.")
        if self.prediction_horizon < 0.0:
            raise ValueError("prediction_horizon не может быть отрицательным")
        if self.prediction_step <= 0.0:
            raise ValueError("prediction_step должен быть положительным")
        if not 0.0 <= self.velocity_alpha <= 1.0:
            raise ValueError("velocity_alpha должна быть от 0 до 1")
        if self.min_dt <= 0.0:
            raise ValueError("min_dt должно быть полжительнымe")

        self.last_clock = None
        self.max_measurement_gap = float(rospy.get_param("~max_measurement_gap", 1.0))
        if not math.isfinite(self.max_measurement_gap) or self.max_measurement_gap <= 0:
            raise ValueError("max_measurement_gap must be finite and positive")
        self.previous_position = None
        self.previous_stamp = None
        self.velocity = None

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.velocity_pub = rospy.Publisher(
            "/prediction/linear/velocity", TwistStamped, queue_size=10
        )
        self.path_pub = rospy.Publisher(
            "/prediction/linear/path", Path, queue_size=10
        )
        self.position_sub = rospy.Subscriber(
            input_topic, PointStamped, self.position_callback, queue_size=10
        )

        rospy.loginfo(
            "Linear predictor: input=%s, fixed_frame=%s, horizon=%.1f s, step=%.1f s, alpha=%.2f",
            input_topic,
            self.fixed_frame,
            self.prediction_horizon,
            self.prediction_step,
            self.velocity_alpha,
        )

    @staticmethod
    def point_is_finite(point):
        return all(math.isfinite(value) for value in (point.x, point.y, point.z))

    def transform_to_fixed_frame(self, message):
        source_frame = message.header.frame_id.lstrip("/")
        if not source_frame:
            rospy.logwarn_throttle(2.0, "Ignoring object position without frame_id")
            return None

        message.header.frame_id = source_frame
        if source_frame == self.fixed_frame:
            return message

        try:
            return self.tf_buffer.transform(
                message, self.fixed_frame, timeout=rospy.Duration(0.1)
            )
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as error:
            rospy.logwarn_throttle(
                2.0,
                "Cannot transform tracked object from %s to %s: %s",
                source_frame,
                self.fixed_frame,
                error,
            )
            return None

    def position_callback(self, message):
        if rospy.is_shutdown():
            return

        now = rospy.Time.now()
        if self.last_clock is not None and now < self.last_clock:
            self.previous_position = self.previous_stamp = self.velocity = None
        self.last_clock = now
        if message.header.stamp == rospy.Time():
            rospy.logwarn_throttle(2.0, "Ignoring object position with zero timestamp")
            return

        fixed_message = self.transform_to_fixed_frame(message)
        if fixed_message is None or not self.point_is_finite(fixed_message.point):
            return

        position = (fixed_message.point.x, fixed_message.point.y)
        stamp = fixed_message.header.stamp

        if self.previous_position is None:
            self.previous_position = position
            self.previous_stamp = stamp
            rospy.loginfo("First object measurement received; waiting to estimate velocity")
            return

        dt = (stamp - self.previous_stamp).to_sec()
        if not math.isfinite(dt) or dt <= self.min_dt:
            rospy.logwarn_throttle(2.0, "Ignoring object measurement with dt=%.6f s", dt)
            return

        if dt > self.max_measurement_gap:
            self.previous_position, self.previous_stamp, self.velocity = position, stamp, None
            return

        measured_vx = (position[0] - self.previous_position[0]) / dt
        measured_vy = (position[1] - self.previous_position[1]) / dt
        if not all(math.isfinite(value) for value in (measured_vx, measured_vy)):
            rospy.logwarn_throttle(2.0, "Ignoring non-finite velocity measurement")
            return

        if self.velocity is None:
            self.velocity = (measured_vx, measured_vy)
        else:
            alpha = self.velocity_alpha
            self.velocity = (
                alpha * measured_vx + (1.0 - alpha) * self.velocity[0],
                alpha * measured_vy + (1.0 - alpha) * self.velocity[1],
            )

        self.previous_position = position
        self.previous_stamp = stamp
        self.publish_velocity(stamp)
        self.publish_prediction(position, stamp)
        self.log_state(position)

    def prediction_times(self):
        count = int(math.floor(self.prediction_horizon / self.prediction_step + 1.0e-9))
        times = [index * self.prediction_step for index in range(count + 1)]
        if not times or self.prediction_horizon - times[-1] > 1.0e-9:
            times.append(self.prediction_horizon)
        return times

    def publish_velocity(self, stamp):
        message = TwistStamped()
        message.header.stamp = stamp
        message.header.frame_id = self.fixed_frame
        message.twist.linear.x = self.velocity[0]
        message.twist.linear.y = self.velocity[1]
        self.velocity_pub.publish(message)

    def publish_prediction(self, position, stamp):
        path = Path()
        path.header.stamp = stamp
        path.header.frame_id = self.fixed_frame

        for prediction_time in self.prediction_times():
            pose = PoseStamped()
            pose.header.stamp = stamp + rospy.Duration(prediction_time)
            pose.header.frame_id = self.fixed_frame
            pose.pose.position.x = position[0] + self.velocity[0] * prediction_time
            pose.pose.position.y = position[1] + self.velocity[1] * prediction_time
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)

        self.path_pub.publish(path)

    def log_state(self, position):
        predictions = []
        for prediction_time in (1.0, 2.0, 3.0):
            if prediction_time <= self.prediction_horizon + 1.0e-9:
                predictions.append(
                    "t+%.1f=(%.3f, %.3f)" % (
                        prediction_time,
                        position[0] + self.velocity[0] * prediction_time,
                        position[1] + self.velocity[1] * prediction_time,
                    )
                )

        rospy.loginfo_throttle(
            1.0,
            "Object: x=%.3f y=%.3f | Velocity: vx=%.3f vy=%.3f | Prediction: %s",
            position[0],
            position[1],
            self.velocity[0],
            self.velocity[1],
            ", ".join(predictions),
        )


if __name__ == "__main__":
    try:
        LinearPredictor()
        rospy.spin()
    except (rospy.ROSInterruptException, ValueError) as error:
        rospy.logerr(str(error))
