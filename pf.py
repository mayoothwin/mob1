from geometry_msgs.msg import Pose, PoseArray, Quaternion, Point
from . pf_base import PFLocaliserBase

from . cluster import Cluster
from . util import rotateQuaternion, distance, closest_pair, merge_two
import numpy as np
import math

class PFLocaliser(PFLocaliserBase):
       
    def __init__(self, logger, clock):
        # ----- Call the superclass constructor
        super().__init__(logger, clock)

        self.rng = np.random.default_rng()
        
        # ----- Set motion model parameters
        self.ODOM_ROTATION_NOISE = 0.4 		# Odometry model rotation noise
        self.ODOM_TRANSLATION_NOISE = 0.4 	# Odometry x axis (forward) noise
        self.ODOM_DRIFT_NOISE = 0.4 		# Odometry y axis (side-side) noise
 
        # ----- Sensor model parameters
        self.NUMBER_PREDICTED_READINGS = 20     # Number of readings to predict
        
        # ------ Initial noise parameters
        self.INITIAL_POS_COV_ARRAY = [[1, 0], [0, 1]] # 0 covariance, 1 variance for both x and y
        self.INITIAL_ORI_VAR = 0.1

        self.POS_NOISE = 0.3
        
        # ------ Other parameters
        self.NUM_PARTICLES = 1000
        self.BASE_QUATERNION = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)

        # ------ Running averages for AMCL
        self.w_fast = 0
        self.w_slow = 0
        self.A_FAST = 0.1
        self.A_SLOW = 0.001

        # ------ Clusters for pose estimation
        self.CLUSTER_THRESHOLD = 3
        self.particle_weights = []

    def initialise_particle_cloud(self, initialpose):
        """
        Set particle cloud to initialpose plus noise

        Called whenever an initialpose message is received (to change the
        starting location of the robot), or a new occupancy_map is received.
        self.particlecloud can be initialised here. Initial pose of the robot
        is also set here.
        
        :Args:
            | initialpose: the initial pose estimate
        :Return:
            | (geometry_msgs.msg.PoseArray) poses of the particles
        """

        initialpose = initialpose.pose.pose

        # Making the assumption that position and orientation are 
        # conditionally independent given initial pose

        # positions generated with gaussian distribution 
        # with given position as mean position and variances 1, covariance 0
        positions = self.rng.multivariate_normal([initialpose.position.x, 
                                                        initialpose.position.y], 
                                                        self.INITIAL_POS_COV_ARRAY, 
                                                        self.NUM_PARTICLES)

        # orientations geneated ith gaussian distribution with given orientation as mean
        orientations = [rotateQuaternion(initialpose.orientation, x) 
                                        for x in self.rng.normal(0, 
                                        self.INITIAL_ORI_VAR, 
                                        self.NUM_PARTICLES)]
 
        self.particlecloud.poses = [Pose(position=Point(x=pos[0], y=pos[1]), orientation=ori)
                                    for (pos, ori) in zip(positions, orientations)]
        
        self._logger.info(f'Initialised {len(self.particlecloud.poses)} particles')
        return self.particlecloud

        # Scatter a few extra particles equally distributed across the map to deal with incorrectly placed pose -- kidnapped robot problem
        # Restrict orientation between pi and -pi or something--might not be truly random.
    
    def update_particle_cloud(self, scan):
        """
        This should use the supplied laser scan to update the current
        particle cloud. i.e. self.particlecloud should be updated.
        
        :Args:
            | scan (sensor_msgs.msg.LaserScan): laser scan to use for update

         """
        
        self._logger.info(f'Updating {len(self.particlecloud.poses)} particles')

        # Calculate weights for every particle
        weights = [self.sensor_model.get_weight(scan, particle) for particle in self.particlecloud.poses]
        self.particle_weights = weights

        # Normalise weights
        s = sum(weights)
        weights = [weight / s for weight in weights]

        # Generate CDF
        cdf = []
        total = 0
        for weight in weights:
            total += weight
            cdf.append(total)

        interval = 1 / self.NUM_PARTICLES
        threshold = interval / 2 # Initialise threshold
        i = 0
        sampled = []

        # Averages for AMCL
        w_avg = total / self.NUM_PARTICLES
        if (self.w_fast != 0 or self.w_slow != 0):
            self.w_fast += self.A_FAST * (w_avg - self.w_fast)
            self.w_slow += self.A_SLOW * (w_avg - self.w_slow)
        else:
            self.w_fast = w_avg
            self.w_slow = w_avg

        # Draw samples
        for j in range(0, self.NUM_PARTICLES):
            p_random = max(0.1, 1 - self.w_fast / self.w_slow)
            
            if self.rng.uniform(0,1) > p_random: # Add a normal particle    
                while threshold > cdf[i]: # Skip until next threshold reached
                    i += 1

                p = self.particlecloud.poses[i]
                noisy = Pose(position=Point(x=(p.position.x+self.POS_NOISE*self.rng.normal(0,1)),
                                            y=(p.position.y+self.POS_NOISE*self.rng.normal(0,1))),
                            orientation=rotateQuaternion(p.orientation, 0.1*self.rng.normal(0,1)))
                sampled.append(noisy) # Insert
            
            else: # Add a random particle
                width = self.sensor_model.map_width * self.sensor_model.map_resolution
                height = self.sensor_model.map_height * self.sensor_model.map_resolution

                x = self.rng.uniform(0, width)
                y = self.rng.uniform(0, height)
                ori = rotateQuaternion(self.BASE_QUATERNION, self.rng.uniform(0, 2*math.pi))

                particle = Pose(position=Point(x=x, y=y), orientation=ori)
                sampled.append(particle)

            threshold += interval # Increment threshold

        self.particlecloud.poses = sampled

        self._logger.info(f'Ended up with {len(self.particlecloud.poses)} particles')

    def estimate_pose(self):
        """
        This should calculate and return an updated robot pose estimate based
        on the particle cloud (self.particlecloud).
        ean = (self.particlecloud)
            | (geometry_msgs.msg.Pose) robot's estimated pose.
         """
        # If no scan, then estimated pose will be meaningless
        if not self.particle_weights:
            return Pose()

        clusters = []

        # Iterate through particles to add them to clusters
        for (particle, weight) in zip(self.particlecloud.poses, self.particle_weights):
        # particlecloud and weights should correspond
            assigned = False

            # Add to the first cluster it matches
            for cluster in clusters:
                if distance(cluster.avg_pose(), particle) < self.CLUSTER_THRESHOLD:
                # Add to cluster
                    cluster.append(particle, weight)
                    assigned = True
                    break

            if not assigned:
            # Create new cluster
                new = Cluster()
                new.append(particle, weight)
                clusters.append(new)
            
        # Merge clusters that are close to each other
        merged = True

        while merged:
            merged = False

            if len(clusters) < 2:
                break
            
            best_i, best_j, best_d = closest_pair(clusters)

            # Merge if close enough
            if best_d < self.CLUSTER_THRESHOLD:
                new = merge_two(clusters[best_i], clusters[best_j])

                clusters.pop(max(best_i, best_j))
                clusters.pop(min(best_i, best_j))

                # Add merged
                clusters.append(new)

                merged = True

        # Find best cluster and return its mean
        best = None
        best_weight = 0
        for cluster in clusters:
            if cluster.total_weight > best_weight:
                best = cluster
                best_weight = cluster.total_weight
        
        return best.avg_pose()
