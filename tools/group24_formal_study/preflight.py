"""Read-only ROS readiness plus two explicitly requested observation checkpoints."""
import json
import math
import time


class Ready:
    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
        from nav_msgs.msg import OccupancyGrid, Odometry
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import String
        from tf2_ros import Buffer, TransformListener
        self.rclpy = rclpy
        rclpy.init()
        self.node = Node('group24_formal_preflight', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.map = self.scan = self.odom = self.status = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(OccupancyGrid, '/map', lambda m: setattr(self, 'map', m), qos)
        self.node.create_subscription(LaserScan, '/scan', lambda m: setattr(self, 'scan', m), qos_profile_sensor_data)
        self.node.create_subscription(Odometry, '/odom', lambda m: setattr(self, 'odom', m), qos_profile_sensor_data)
        self.node.create_subscription(String, '/markov_loc/status', self.on_status, qos)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self.node)

    def on_status(self, msg):
        try: self.status = json.loads(msg.data)
        except ValueError: pass

    def wait(self, predicate, timeout=45, processes=()):
        deadline = time.monotonic()+timeout
        while not predicate():
            if any(p.poll() is not None for p in processes):
                raise RuntimeError('A required scene/localiser/recorder process exited')
            if time.monotonic() > deadline:
                raise RuntimeError('Readiness timeout; inspect saved logs')
            self.rclpy.spin_once(self.node, timeout_sec=0.1)

    def call(self, kind, name, request):
        client = self.node.create_client(kind, name)
        try:
            if not client.wait_for_service(timeout_sec=5):
                raise RuntimeError('Missing service: '+name)
            future = client.call_async(request)
            self.wait(future.done, 8)
            return future.result()
        finally:
            self.node.destroy_client(client)

    def clock(self):
        return self.node.get_clock().now().nanoseconds*1e-9

    def spin_for(self, duration):
        end = time.monotonic()+duration
        while time.monotonic()<end:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)

    def ensure_slam_active(self, report, processes=(), timeout=30):
        from lifecycle_msgs.srv import GetState, ChangeState
        from startup import REVISION, requested_transition
        started = time.monotonic()
        previous, stable_since = None, started
        attempted = set()
        report.update(revision=REVISION, events=[], motion_requested=False,
                      active_mapper_reset=False)
        while time.monotonic()-started < timeout:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError('Simulation exited during SLAM bootstrap')
            elapsed = time.monotonic()-started
            try:
                state = self.call(GetState,'/slam_toolbox/get_state',GetState.Request()).current_state.id
            except RuntimeError as exc:
                report['events'].append({'elapsed_s':elapsed,'read_state_error':str(exc)})
                self.spin_for(0.3)
                continue
            if state != previous:
                stable_since = time.monotonic()
                report['events'].append({'elapsed_s':elapsed,'state':state})
                previous = state
            if state == 3:
                report.update(final_state=3,recovery_requested=bool(attempted))
                return
            if state == 4:
                raise RuntimeError('SLAM node finalized during startup')
            action = requested_transition(state,elapsed,time.monotonic()-stable_since,attempted)
            if action is not None:
                attempted.add(action)
                event = {'elapsed_s':elapsed,'observed_state':state,'request_transition':action}
                report['events'].append(event)
                request = ChangeState.Request()
                request.transition.id = action
                try:
                    event['service_success'] = self.call(ChangeState,'/slam_toolbox/change_state',request).success
                except RuntimeError as exc:
                    # A lost reply does not prove that a transition failed.
                    # Re-read the actual state; do not blindly repeat it.
                    event['service_error'] = str(exc)
            self.spin_for(0.25)
        report['final_state'] = previous
        raise RuntimeError('SLAM did not become active after bounded state-aware bootstrap')

    def checkpoint(self):
        from std_srvs.srv import Trigger
        from markov_loc.confidence import interpret
        reply = self.call(Trigger, '/markov_loc/observe_now', Trigger.Request())
        if not reply.success:
            raise RuntimeError('Checkpoint failed: '+reply.message)
        ck = json.loads(reply.message)
        stamp = ck['scan_stamp']
        self.wait(lambda: self.status is not None and self.status.get('stamp',-1)>=stamp-0.001, 8)
        status = self.status.copy()
        verdict = interpret(status)
        age = self.clock()-stamp
        if not -0.25<=age<=2 or verdict['level'] not in ('OK','CAUTION') or status.get('slam_consistent') is not True:
            raise RuntimeError('Checkpoint is stale or localisation is unsuitable; no pretrial spin is requested')
        return {'checkpoint':ck,'status':status,'verdict':verdict,'sim_age_s':age}

    def inspect(self):
        from lifecycle_msgs.srv import GetState
        from rcl_interfaces.srv import GetParameters
        from rclpy.time import Time
        deadline = time.monotonic()+30
        while True:
            states = {}
            for name in ('/slam_toolbox','/planner_server','/controller_server','/bt_navigator'):
                states[name] = self.call(GetState, name+'/get_state', GetState.Request()).current_state.id
            if all(v==3 for v in states.values()): break
            if time.monotonic()>deadline:
                raise RuntimeError('SLAM/navigation lifecycle nodes did not all become active')
            self.spin_for(0.3)
        fields = {}
        for name, param in (('/bt_navigator','default_server_timeout'),('/slam_toolbox','check_min_dist_and_heading_precisely')):
            req = GetParameters.Request(names=[param])
            values = self.call(GetParameters,name+'/get_parameters',req).values
            if not values or values[0].type==0:
                raise RuntimeError('Runtime parameter unavailable: '+param)
            v = values[0]
            fields[param] = {1:v.bool_value,2:v.integer_value,3:v.double_value}.get(v.type)
        if fields != {'default_server_timeout':20,'check_min_dist_and_heading_precisely':False}:
            raise RuntimeError('Runtime parameters differ from frozen peer configuration: '+str(fields))
        transform = self.buffer.lookup_transform('map','base_link',Time()).transform
        pos = [transform.translation.x,transform.translation.y]
        twist = self.odom.twist.twist
        if math.hypot(*pos)>0.35 or abs(twist.linear.x)>0.02 or abs(twist.angular.z)>0.03:
            raise RuntimeError('Robot is not stationary near the fresh map origin')
        if not 0<self.clock()<180:
            raise RuntimeError('Simulation clock does not look like a newly started scene')
        return {'states':states,'runtime_parameters':fields,'pose_map':pos,
                'sim_clock_s':self.clock(),'map_width':self.map.info.width,
                'map_height':self.map.info.height,'map_resolution':self.map.info.resolution,
                'checkpoint_1':self.checkpoint()}

    def close(self):
        # spin_once is only called synchronously, so there is no background spin
        # thread to race with entity destruction.
        self.listener.unregister()
        self.node.destroy_node()
        if self.rclpy.ok(): self.rclpy.shutdown()
