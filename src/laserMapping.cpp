// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <csignal>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <map>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <rclcpp/rclcpp.hpp>
#include <Eigen/Core>
#include "IMU_Processing.hpp"
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include "preprocess.h"
#include <ikd-Tree/ikd_Tree.h>

// ros通信
#include <std_msgs/msg/float64_multi_array.hpp>

#include <Eigen/Dense>
#include <pcl/search/impl/search.hpp>
#include <pcl/range_image/range_image.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/common/common.h>
#include <pcl/common/transforms.h>
#include <pcl/registration/icp.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/crop_box.h>
#include <pcl_conversions/pcl_conversions.h>

// gstam
#include <gtsam/geometry/Rot3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/navigation/GPSFactor.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>

#define INIT_TIME           (0.1)
#define LASER_POINT_COV     (0.001)
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

// gtsam
gtsam::NonlinearFactorGraph gtSAMgraph;
gtsam::Values initialEstimate;
gtsam::Values optimizedEstimate;
gtsam::ISAM2 *isam;
gtsam::Values isamCurrentEstimate;
// 选定关键帧时的阈值
float surroundingkeyframeAddingDistThreshold;  //  判断是否为关键帧的距离阈值
float surroundingkeyframeAddingAngleThreshold; //  判断是否为关键帧的角度阈值
float surroundingKeyframeDensity;
float surroundingKeyframeSearchRadius;
/*** RTK parameter Value ***/
float rtk_cov_threshold = 2;          //   rtk方向角和高度差的协方差阈值
float pose_cov_threshold = 0.10;        //  位姿协方差阈值  from isam2
struct RtkData {
    double timestamp;                  // 时间戳
    double x;                          // X 坐标
    double y;                          // Y 坐标
    double z;                          // Z 坐标
    Eigen::Matrix3d covariance;        // 3x3 协方差矩阵
};

// ros::Publisher pubRtkPose;

std::deque<RtkData> rtk_data_buffer;
Eigen::Matrix4d T_IR = Eigen::Matrix4d::Identity();;
std::vector<double> rotation_data(9, 0.0);
std::vector<double> translation_data(3, 0.0);
bool factor_graph_en = true;
bool gps_factor_en = false;
bool   imu_z_init_en = false, z_init_flag = false;
M3D    z_init_rot = Eigen::Matrix3d::Identity();

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true, sam_path_en = true;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;
string map_frame = "map";
string odom_frame = "odom";
string base_frame = "base_link";
double map_leaf_size = 0.1;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_EKF_inited;
std::atomic<bool> flg_exit{false};
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;
bool    is_first_lidar = true;

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<double>                     arrival_buffer;   // steady_clock 到达时刻，与 time_buffer 同步出入队
deque<PointCloudXYZI::Ptr>        lidar_buffer;

/*** Timing log (baseline / multi-thread comparison) ***/
bool   timing_log_en = true;
FILE  *timing_frontend_fp = nullptr, *timing_backend_fp = nullptr, *timing_loop_fp = nullptr;
double current_scan_arrival = 0.0;      // 当前正在处理的这帧点云的到达时刻
int    current_is_keyframe = 0;

struct KeyFrame
{
    int id = 0;
    double time = 0.0;
    gtsam::Pose3 pose_odom;
    Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Identity();
    PointCloudXYZI::Ptr cloud;
    Eigen::Isometry3d T_b_lidar = Eigen::Isometry3d::Identity();
    double t_enqueue = 0.0;
};

std::deque<KeyFrame> keyframe_queue;
std::mutex mtx_kf_queue;
std::condition_variable cv_backend;

std::vector<Eigen::Isometry3d> keyframe_T_b_lidar;
std::vector<gtsam::Pose3> keyframe_pose_odom;

gtsam::Pose3 T_map_odom;
std::mutex mtx_map_odom;
std::atomic<double> frontend_latest_stamp{0.0};

std::atomic<bool> pcd_saving{false};
std::thread pcd_save_thread;

inline double steady_now_sec()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void open_timing_logs()
{
    if (!timing_log_en) return;
    string dir = root_dir + "/Log/";
    timing_frontend_fp = fopen((dir + "timing_frontend.csv").c_str(), "w");
    timing_backend_fp  = fopen((dir + "timing_backend.csv").c_str(), "w");
    timing_loop_fp     = fopen((dir + "timing_loop.csv").c_str(), "w");
    if (timing_frontend_fp) fprintf(timing_frontend_fp, "lidar_time,frontend_ms,latency_ms,is_keyframe,backend_in_frontend_ms,odom_x,odom_y,odom_z\n");
    if (timing_backend_fp)  fprintf(timing_backend_fp,  "kf_id,queue_wait_ms,optimize_ms,marginal_cov_ms,loop_added\n");
    if (timing_loop_fp)     fprintf(timing_loop_fp,     "kf_cur,kf_pre,icp_ms,success\n");
}

void close_timing_logs()
{
    if (timing_frontend_fp) { fclose(timing_frontend_fp); timing_frontend_fp = nullptr; }
    if (timing_backend_fp)  { fclose(timing_backend_fp);  timing_backend_fp  = nullptr; }
    if (timing_loop_fp)     { fclose(timing_loop_fp);     timing_loop_fp     = nullptr; }
}

deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
vect3 pos_lid;

nav_msgs::msg::Path path;
nav_msgs::msg::Odometry odomAftMapped;
geometry_msgs::msg::Quaternion geoQuat;
geometry_msgs::msg::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

/*back end*/
vector<pcl::PointCloud<PointType>::Ptr> cornerCloudKeyFrames; // 历史所有关键帧的角点集合（降采样）
vector<pcl::PointCloud<PointType>::Ptr> surfCloudKeyFrames;   // 历史所有关键帧的平面点集合（降采样）
pcl::PointCloud<PointType>::Ptr cloudKeyPoses3D(new pcl::PointCloud<PointType>());         // 历史关键帧位姿（位置）
pcl::PointCloud<PointTypePose>::Ptr cloudKeyPoses6D(new pcl::PointCloud<PointTypePose>()); // 历史关键帧位姿
pcl::PointCloud<PointType>::Ptr copy_cloudKeyPoses3D(new pcl::PointCloud<PointType>());
pcl::PointCloud<PointTypePose>::Ptr copy_cloudKeyPoses6D(new pcl::PointCloud<PointTypePose>());

float transformTobeMapped[6] = {0.0f}; //  当前帧的位姿(world系下)
nav_msgs::msg::Path sam_path;

// voxel filter paprams
float odometrySurfLeafSize;
float mappingCornerLeafSize;
float mappingSurfLeafSize;

float z_tollerance;
float rotation_tollerance;

// CPU Params
int numberOfCores = 4;
double mappingProcessInterval;

/*loop clousre*/
bool startFlag = true;
bool loopClosureEnableFlag;
float loopClosureFrequency; //   回环检测频率
int surroundingKeyframeSize;
float historyKeyframeSearchRadius;   // 回环检测 radius kdtree搜索半径
float historyKeyframeSearchTimeDiff; //  帧间时间阈值
int historyKeyframeSearchNum;        //   回环时多少个keyframe拼成submap
float historyKeyframeFitnessScore;   // icp 匹配阈值
bool potentialLoopFlag = false;


int ori_index = 0;  //  fastlio当前帧的index
std::unordered_map<int, int> keyframe_to_original;

bool aLoopIsClosed = false;
map<int, int> loopIndexContainer; // from new to old
vector<pair<int, int>> loopIndexQueue;
vector<gtsam::Pose3> loopPoseQueue;
vector<gtsam::noiseModel::Diagonal::shared_ptr> loopNoiseQueue;
deque<std_msgs::msg::Float64MultiArray> loopInfoVec;

// 局部关键帧构建的map点云，对应kdtree，用于scan-to-map找相邻点
pcl::KdTreeFLANN<PointType>::Ptr kdtreeCornerFromMap(new pcl::KdTreeFLANN<PointType>());
pcl::KdTreeFLANN<PointType>::Ptr kdtreeSurfFromMap(new pcl::KdTreeFLANN<PointType>());

pcl::KdTreeFLANN<PointType>::Ptr kdtreeSurroundingKeyPoses(new pcl::KdTreeFLANN<PointType>());
pcl::KdTreeFLANN<PointType>::Ptr kdtreeHistoryKeyPoses(new pcl::KdTreeFLANN<PointType>());

// 降采样
pcl::VoxelGrid<PointType> downSizeFilterCorner;
// pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterICP;
pcl::VoxelGrid<PointType> downSizeFilterSurroundingKeyPoses; // for surrounding key poses of scan-to-map optimization

std::mutex mtx;
std::mutex mtxLoopInfo;

// global map visualization radius
float globalMapVisualizationSearchRadius;
float globalMapVisualizationPoseDensity;
float globalMapVisualizationLeafSize;

bool recontructKdTree = false;
int updateKdtreeCount = 0 ;        //  每100次更新一次
bool visulize_IkdtreeMap = false;            //  visual iktree submap

// 退出时写出最终关键帧位姿（基线版本：cloudKeyPoses6D 即最终结果）
void write_keyframes_csv()
{
    if (!timing_log_en) return;
    string path = root_dir + "/Log/keyframes.csv";
    FILE *fp_kf = fopen(path.c_str(), "w");
    if (!fp_kf) return;
    fprintf(fp_kf, "id,time,x,y,z,roll,pitch,yaw\n");
    for (size_t i = 0; i < cloudKeyPoses6D->points.size(); ++i)
    {
        const PointTypePose &p = cloudKeyPoses6D->points[i];
        fprintf(fp_kf, "%zu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", i, p.time, p.x, p.y, p.z, p.roll, p.pitch, p.yaw);
    }
    fclose(fp_kf);
}


void SigHandle(int sig)
{
    flg_exit = true;
    std::cout << "catch sig %d" << sig << std::endl;
    sig_buffer.notify_all();
    cv_backend.notify_all();
    rclcpp::shutdown();
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::UniquePtr msg) 
{
    mtx_buffer.lock();
    scan_count ++;
    double cur_time = get_time_sec(msg->header.stamp);
    double preprocess_start_time = omp_get_wtime();
    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();
        time_buffer.clear();
        arrival_buffer.clear();
    }
    if (is_first_lidar)
    {
        is_first_lidar = false;
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(cur_time);
    arrival_buffer.push_back(steady_now_sec());
    last_timestamp_lidar = cur_time;
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;
void livox_pcl_cbk(const livox_ros_driver2::msg::CustomMsg::UniquePtr msg) 
{
    mtx_buffer.lock();
    double cur_time = get_time_sec(msg->header.stamp);
    double preprocess_start_time = omp_get_wtime();
    scan_count ++;
    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();
        time_buffer.clear();
        arrival_buffer.clear();
    }
    if(is_first_lidar)
    {
        is_first_lidar = false;
    }
    last_timestamp_lidar = cur_time;
    
    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty() )
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);
    arrival_buffer.push_back(steady_now_sec());
    
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void imu_cbk(const sensor_msgs::msg::Imu::UniquePtr msg_in)
{
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::msg::Imu::SharedPtr msg(new sensor_msgs::msg::Imu(*msg_in));
    

    msg->header.stamp = get_ros_time(get_time_sec(msg_in->header.stamp) - time_diff_lidar_to_imu);
    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        rclcpp::Time(timediff_lidar_wrt_imu + get_time_sec(msg_in->header.stamp));
    }

    double timestamp = get_time_sec(msg->header.stamp);

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double lidar_mean_scantime = 0.0;
int    scan_num = 0;
bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            std::cerr << "Too few input point cloud!\n";
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = get_time_sec(imu_buffer.front()->header.stamp);
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = get_time_sec(imu_buffer.front()->header.stamp);
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    if (!arrival_buffer.empty())
    {
        current_scan_arrival = arrival_buffer.front();
        arrival_buffer.pop_front();
    }
    lidar_pushed = false;
    return true;
}

int process_increments = 0;
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI());
void publish_frame_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        sensor_msgs::msg::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        // laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
        laserCloudmsg.header.frame_id = odom_frame;
        pubLaserCloudFull->publish(laserCloudmsg);
        publish_count -= PUBFRAME_PERIOD;
    }
}

void publish_frame_body(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
    laserCloudmsg.header.frame_id = base_frame;
    pubLaserCloudFull_body->publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::msg::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = get_ros_time(lidar_end_time);
    laserCloudFullRes3.header.frame_id = odom_frame;
    pubLaserCloudEffect->publish(laserCloudFullRes3);
}

void publish_map(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap)
{
    PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
    int size = laserCloudFullRes->points.size();
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                            &laserCloudWorld->points[i]);
    }
    *pcl_wait_pub += *laserCloudWorld;

    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*pcl_wait_pub, laserCloudmsg);
    // laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
    laserCloudmsg.header.frame_id = odom_frame;
    pubLaserCloudMap->publish(laserCloudmsg);
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

void publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped, std::unique_ptr<tf2_ros::TransformBroadcaster> & tf_br)
{
    odomAftMapped.header.frame_id = odom_frame;
    odomAftMapped.child_frame_id = base_frame;
    odomAftMapped.header.stamp = get_ros_time(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped->publish(odomAftMapped);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    geometry_msgs::msg::TransformStamped trans;
    trans.header.frame_id = odom_frame;
    trans.header.stamp = odomAftMapped.header.stamp;
    trans.child_frame_id = base_frame;
    trans.transform.translation.x = odomAftMapped.pose.pose.position.x;
    trans.transform.translation.y = odomAftMapped.pose.pose.position.y;
    trans.transform.translation.z = odomAftMapped.pose.pose.position.z;
    trans.transform.rotation.w = odomAftMapped.pose.pose.orientation.w;
    trans.transform.rotation.x = odomAftMapped.pose.pose.orientation.x;
    trans.transform.rotation.y = odomAftMapped.pose.pose.orientation.y;
    trans.transform.rotation.z = odomAftMapped.pose.pose.orientation.z;
    tf_br->sendTransform(trans);
}

void publish_path(rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = get_ros_time(lidar_end_time); // ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = odom_frame;

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.poses.push_back(msg_body_pose);
        pubPath->publish(path);
    }
}

void publish_sam_path(rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubSamPath, double stamp)
{
    /*** if path is too large, the rvis will crash ***/
    static int kkk = 0;
    kkk++;
    if (kkk % 10 == 0) 
    {
        sam_path.header.stamp = get_ros_time(stamp);
        sam_path.header.frame_id = map_frame;
        pubSamPath->publish(sam_path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    double match_start = omp_get_wtime();
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    total_residual = 0.0; 

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
            }
        }
    }
    
    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }

    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        std::cerr << "No Effective Points!" << std::endl;
        // ROS_WARN("No Effective Points! \n");
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    match_time  += omp_get_wtime() - match_start;
    double solve_start_  = omp_get_wtime();
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12); //23
    ekfom_data.h.resize(effct_feat_num);

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
    }
    solve_time += omp_get_wtime() - solve_start_;
}
/**
 * 两点间距离计算
*/
float pointDistance(PointType p1, PointType p2)
{
    return sqrt(pow(p1.x - p2.x, 2) + pow(p1.y - p2.y, 2) + pow(p1.z - p2.z, 2));
}


void updateSamPath(const PointTypePose &pose_in)
{
    string odometryFrame = map_frame;

    // 创建 PoseStamped消息
    geometry_msgs::msg::PoseStamped pose_stamped;

    // 设置时间戳 （ROS2方式）
    pose_stamped.header.stamp = rclcpp::Time(pose_in.time * 1e9); // TODO: 确认时间戳
    pose_stamped.header.frame_id = odometryFrame;

    // 将位置信息转换为Eigen向量
    Eigen::Vector3d original_position(pose_in.x, pose_in.y, pose_in.z);

    // 位置旋转变换
    Eigen::Vector3d rotated_position = z_init_rot * original_position;

    // 更新后的位置信息
    pose_stamped.pose.position.x = rotated_position.x();
    pose_stamped.pose.position.y = rotated_position.y();
    pose_stamped.pose.position.z = rotated_position.z();

    // 姿态旋转变换
    // 欧拉角转四元数
    Eigen::Quaterniond quaternion =  Eigen::AngleAxisd(pose_in.yaw, Eigen::Vector3d::UnitZ())
                                   * Eigen::AngleAxisd(pose_in.pitch, Eigen::Vector3d::UnitY())
                                   * Eigen::AngleAxisd(pose_in.roll, Eigen::Vector3d::UnitX());

    // 四元数转旋转矩阵
    Eigen::Matrix3d rotated_matrix = quaternion.toRotationMatrix();

    // 融合旋转矩阵
    Eigen::Matrix3d rotated_attitude = z_init_rot * rotated_matrix;

    // 旋转矩阵转四元数
    Eigen::Quaterniond q(rotated_attitude);

    pose_stamped.pose.orientation.x = q.x();
    pose_stamped.pose.orientation.y = q.y();
    pose_stamped.pose.orientation.z = q.z();
    pose_stamped.pose.orientation.w = q.w();

    // 更新全局路径
    sam_path.poses.push_back(pose_stamped);
}

/* 欧拉角 → 四元数 */
Eigen::Quaterniond EulerToQuat(float roll_, float pitch_, float yaw_)
{
    Eigen::Quaterniond q; // 四元数 q 和 -q是相等的
    Eigen::AngleAxisd roll(double(roll_), Eigen::Vector3d::UnitX());
    Eigen::AngleAxisd pitch(double(pitch_), Eigen::Vector3d::UnitY());
    Eigen::AngleAxisd yaw(double(yaw_), Eigen::Vector3d::UnitZ());
    q = yaw * pitch * roll;
    q.normalize();
    return q;
}

/* 位姿格式变换：PointTypePose → gtsam::Pose3 */
gtsam::Pose3 pclPointTogtsamPose3(PointTypePose thisPoint)
{
    double roll = static_cast<double>(thisPoint.roll);
    double pitch = static_cast<double>(thisPoint.pitch);
    double yaw = static_cast<double>(thisPoint.yaw);
    double x = static_cast<double>(thisPoint.x);
    double y = static_cast<double>(thisPoint.y);
    double z = static_cast<double>(thisPoint.z);

    return gtsam::Pose3(gtsam::Rot3::RzRyRx(roll, pitch, yaw),
                        gtsam::Point3(x, y, z));
}

/* 位姿格式变换：float数组 → gtsam::Pose3 */
gtsam::Pose3 trans2gtsamPose(float transformIn[])
{
    return gtsam::Pose3(gtsam::Rot3::RzRyRx(transformIn[0], transformIn[1], transformIn[2]),
                        gtsam::Point3(transformIn[3], transformIn[4], transformIn[5]));
}

/* 位姿格式变换：PointTypePose → Eigen::Affine3f */
Eigen::Affine3f pclPointToAffine3f(PointTypePose thisPoint)
{
    return pcl::getTransformation(thisPoint.x, thisPoint.y, thisPoint.z, thisPoint.roll, thisPoint.pitch, thisPoint.yaw);
}

/* 位姿格式变换：float数组 → Eigen::Affine3f */
Eigen::Affine3f trans2Affine3f(float transformIn[])
{
    return pcl::getTransformation(transformIn[3], transformIn[4], transformIn[5], transformIn[0], transformIn[1], transformIn[2]);
}

/* 位姿格式变换：float数组 → PointTypePose */
PointTypePose trans2PointTypePose(float transformIn[])
{
    PointTypePose thisPose6D;
    thisPose6D.x = transformIn[3];
    thisPose6D.y = transformIn[4];
    thisPose6D.z = transformIn[5];
    thisPose6D.roll = transformIn[0];
    thisPose6D.pitch = transformIn[1];
    thisPose6D.yaw = transformIn[2];
    return thisPose6D;
}

/* 判断矩阵是否近似单位阵 */
bool is_identity_with_tolerance(const Eigen::Matrix4d& mat, double tolerance = 1e-6) {
    // 判断矩阵是否接近单位矩阵
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if ((i == j && std::fabs(mat(i, j) - 1) > tolerance) || 
                (i != j && std::fabs(mat(i, j)) > tolerance)) {
                return false;
            }
        }
    }

    return true;
}




class LaserMappingNode : public rclcpp::Node
{
public:
    LaserMappingNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions()) : Node("laser_mapping", options)
    {
        this->declare_parameter<bool>("publish.path_en", true);
        this->declare_parameter<bool>("publish.sam_path_en", true);
        this->declare_parameter<bool>("publish.effect_map_en", false);
        this->declare_parameter<bool>("publish.map_en", false);
        this->declare_parameter<bool>("publish.scan_publish_en", true);
        this->declare_parameter<bool>("publish.dense_publish_en", true);
        this->declare_parameter<bool>("publish.scan_bodyframe_pub_en", true);
        this->declare_parameter<int>("max_iteration", 4);
        this->declare_parameter<string>("map_file_path", "");
        this->declare_parameter<string>("common.lid_topic", "/livox/lidar");
        this->declare_parameter<string>("common.imu_topic", "/livox/imu");
        this->declare_parameter<bool>("common.time_sync_en", false);
        this->declare_parameter<double>("common.time_offset_lidar_to_imu", 0.0);
        this->declare_parameter<double>("filter_size_corner", 0.5);
        this->declare_parameter<double>("filter_size_surf", 0.5);
        this->declare_parameter<double>("filter_size_map", 0.5);
        this->declare_parameter<double>("cube_side_length", 200.);
        this->declare_parameter<float>("mapping.det_range", 300.);
        this->declare_parameter<double>("mapping.fov_degree", 180.);
        this->declare_parameter<double>("mapping.gyr_cov", 0.1);
        this->declare_parameter<double>("mapping.acc_cov", 0.1);
        this->declare_parameter<double>("mapping.b_gyr_cov", 0.0001);
        this->declare_parameter<double>("mapping.b_acc_cov", 0.0001);
        this->declare_parameter<double>("preprocess.blind", 0.01);
        this->declare_parameter<int>("preprocess.lidar_type", AVIA);
        this->declare_parameter<int>("preprocess.scan_line", 16);
        this->declare_parameter<int>("preprocess.timestamp_unit", US);
        this->declare_parameter<int>("preprocess.scan_rate", 10);
        this->declare_parameter<int>("point_filter_num", 2);
        this->declare_parameter<bool>("feature_extract_enable", false);
        this->declare_parameter<bool>("runtime_pos_log_enable", false);
        this->declare_parameter<bool>("mapping.extrinsic_est_en", true);
        this->declare_parameter<bool>("pcd_save.pcd_save_en", false);
        this->declare_parameter<int>("pcd_save.interval", -1);
        this->declare_parameter<vector<double>>("mapping.extrinsic_T", vector<double>());
        this->declare_parameter<vector<double>>("mapping.extrinsic_R", vector<double>());
        // // 声明新加的参数
        this->declare_parameter<float>("voxel_filter_paprams.odometrySurfLeafSize", 0.2);
        this->declare_parameter<float>("voxel_filter_paprams.mappingCornerLeafSize", 0.2);
        this->declare_parameter<float>("voxel_filter_paprams.mappingSurfLeafSize", 0.2);
        this->declare_parameter<float>("robot_motion_constraint.z_tollerance", std::numeric_limits<float>::max());
        this->declare_parameter<float>("robot_motion_constraint.rotation_tollerance", std::numeric_limits<float>::max());
        this->declare_parameter<int>("cpu_params.numberOfCores", 2);
        this->declare_parameter<double>("cpu_params.mappingProcessInterval", 0.15);
        this->declare_parameter<float>("surrounding_map.surroundingkeyframeAddingDistThreshold", 20.0);
        this->declare_parameter<float>("surrounding_map.surroundingkeyframeAddingAngleThreshold", 0.2);
        this->declare_parameter<float>("surrounding_map.surroundingKeyframeDensity", 1.0);
        this->declare_parameter<float>("surrounding_map.surroundingKeyframeSearchRadius", 50.0);
        this->declare_parameter<bool>("factor_graph.factor_graph_en", false);
        this->declare_parameter<double>("factor_graph.odom_cov_scale", 1.0);
        this->declare_parameter<bool>("lc.loopClosureEnableFlag", false);
        this->declare_parameter<float>("lc.loopClosureFrequency", 1.0);
        this->declare_parameter<int>("lc.surroundingKeyframeSize", 50);
        this->declare_parameter<float>("lc.historyKeyframeSearchRadius", 10.0);
        this->declare_parameter<float>("lc.historyKeyframeSearchTimeDiff", 30.0);
        this->declare_parameter<int>("lc.historyKeyframeSearchNum", 25);
        this->declare_parameter<float>("lc.historyKeyframeFitnessScore", 0.3);
        // 声明可视化相关参数
        this->declare_parameter<float>("visualize.globalMapVisualizationSearchRadius", 1e3);
        this->declare_parameter<float>("visualize.globalMapVisualizationPoseDensity", 10.0);
        this->declare_parameter<float>("visualize.globalMapVisualizationLeafSize", 1.0);
        this->declare_parameter<bool>("iktree.visulize_IkdtreeMap", false);
        this->declare_parameter<bool>("iktree.recontructKdTree", false);
        this->declare_parameter<bool>("timing_log_en", true);
        this->declare_parameter<string>("common.map_frame", "map");
        this->declare_parameter<string>("common.odom_frame", "odom");
        this->declare_parameter<string>("common.base_frame", "base_link");
        this->declare_parameter<double>("pcd_save.map_leaf_size", 0.1);


        this->get_parameter_or<bool>("publish.path_en", path_en, true);
        this->get_parameter_or<bool>("publish.sam_path_en", sam_path_en, true);
        this->get_parameter_or<bool>("publish.effect_map_en", effect_pub_en, false);
        this->get_parameter_or<bool>("publish.map_en", map_pub_en, false);
        this->get_parameter_or<bool>("publish.scan_publish_en", scan_pub_en, true);
        this->get_parameter_or<bool>("publish.dense_publish_en", dense_pub_en, true);
        this->get_parameter_or<bool>("publish.scan_bodyframe_pub_en", scan_body_pub_en, true);
        this->get_parameter_or<int>("max_iteration", NUM_MAX_ITERATIONS, 4);
        this->get_parameter_or<string>("map_file_path", map_file_path, "");
        this->get_parameter_or<string>("common.lid_topic", lid_topic, "/livox/lidar");
        this->get_parameter_or<string>("common.imu_topic", imu_topic,"/livox/imu");
        this->get_parameter_or<bool>("common.time_sync_en", time_sync_en, false);
        this->get_parameter_or<double>("common.time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
        this->get_parameter_or<string>("common.map_frame", map_frame, "map");
        this->get_parameter_or<string>("common.odom_frame", odom_frame, "odom");
        this->get_parameter_or<string>("common.base_frame", base_frame, "base_link");
        this->get_parameter_or<double>("pcd_save.map_leaf_size", map_leaf_size, 0.1);
        this->get_parameter_or<double>("filter_size_corner",filter_size_corner_min,0.5);
        this->get_parameter_or<double>("filter_size_surf",filter_size_surf_min,0.5);
        this->get_parameter_or<double>("filter_size_map",filter_size_map_min,0.5);
        this->get_parameter_or<double>("cube_side_length",cube_len,200.f);
        this->get_parameter_or<float>("mapping.det_range",DET_RANGE,300.f);
        this->get_parameter_or<double>("mapping.fov_degree",fov_deg,180.f);
        this->get_parameter_or<double>("mapping.gyr_cov",gyr_cov,0.1);
        this->get_parameter_or<double>("mapping.acc_cov",acc_cov,0.1);
        this->get_parameter_or<double>("mapping.b_gyr_cov",b_gyr_cov,0.0001);
        this->get_parameter_or<double>("mapping.b_acc_cov",b_acc_cov,0.0001);
        this->get_parameter_or<double>("preprocess.blind", p_pre->blind, 0.01);
        this->get_parameter_or<int>("preprocess.lidar_type", p_pre->lidar_type, AVIA);
        this->get_parameter_or<int>("preprocess.scan_line", p_pre->N_SCANS, 16);
        this->get_parameter_or<int>("preprocess.timestamp_unit", p_pre->time_unit, US);
        this->get_parameter_or<int>("preprocess.scan_rate", p_pre->SCAN_RATE, 10);
        this->get_parameter_or<int>("point_filter_num", p_pre->point_filter_num, 2);
        this->get_parameter_or<bool>("feature_extract_enable", p_pre->feature_enabled, false);
        this->get_parameter_or<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
        this->get_parameter_or<bool>("mapping.extrinsic_est_en", extrinsic_est_en, true);
        this->get_parameter_or<bool>("pcd_save.pcd_save_en", pcd_save_en, false);
        this->get_parameter_or<int>("pcd_save.interval", pcd_save_interval, -1);
        this->get_parameter_or<vector<double>>("mapping.extrinsic_T", extrinT, vector<double>());
        this->get_parameter_or<vector<double>>("mapping.extrinsic_R", extrinR, vector<double>());

        RCLCPP_INFO(this->get_logger(), "p_pre->lidar_type %d", p_pre->lidar_type);

        // // 新加的一些参数，使用get_parameter_or获取参数，如果没有设置则使用默认值
        this->get_parameter_or<float>("voxel_filter_paprams.odometrySurfLeafSize", odometrySurfLeafSize, 0.2);
        this->get_parameter_or<float>("voxel_filter_paprams.mappingCornerLeafSize", mappingCornerLeafSize, 0.2);
        this->get_parameter_or<float>("voxel_filter_paprams.mappingSurfLeafSize", mappingSurfLeafSize, 0.2);
        this->get_parameter_or<float>("robot_motion_constraint.z_tollerance", z_tollerance, std::numeric_limits<float>::max());
        this->get_parameter_or<float>("robot_motion_constraint.rotation_tollerance", rotation_tollerance, std::numeric_limits<float>::max());
        this->get_parameter_or<int>("cpu_params.numberOfCores", numberOfCores, 2);
        this->get_parameter_or<double>("cpu_params.mappingProcessInterval", mappingProcessInterval, 0.15);
        this->get_parameter_or<float>("surrounding_map.surroundingkeyframeAddingDistThreshold", surroundingkeyframeAddingDistThreshold, 20.0);
        this->get_parameter_or<float>("surrounding_map.surroundingkeyframeAddingAngleThreshold", surroundingkeyframeAddingAngleThreshold, 0.2);
        this->get_parameter_or<float>("surrounding_map.surroundingKeyframeDensity", surroundingKeyframeDensity, 1.0);
        this->get_parameter_or<float>("surrounding_map.surroundingKeyframeSearchRadius", surroundingKeyframeSearchRadius, 50.0);
        this->get_parameter_or<bool>("factor_graph.factor_graph_en", factor_graph_en, false);
        this->get_parameter_or<double>("factor_graph.odom_cov_scale", odom_cov_scale_, 1.0);
        if (odom_cov_scale_ <= 0.0) {
            RCLCPP_WARN(this->get_logger(),
                "factor_graph.odom_cov_scale must be > 0, got %f; using 1.0", odom_cov_scale_);
            odom_cov_scale_ = 1.0;
        }
        this->get_parameter_or<bool>("lc.loopClosureEnableFlag", loopClosureEnableFlag, false);
        this->get_parameter_or<float>("lc.loopClosureFrequency", loopClosureFrequency, 1.0);
        this->get_parameter_or<int>("lc.surroundingKeyframeSize", surroundingKeyframeSize, 50);
        this->get_parameter_or<float>("lc.historyKeyframeSearchRadius", historyKeyframeSearchRadius, 10.0);
        this->get_parameter_or<float>("lc.historyKeyframeSearchTimeDiff", historyKeyframeSearchTimeDiff, 30.0);
        this->get_parameter_or<int>("lc.historyKeyframeSearchNum", historyKeyframeSearchNum, 25);
        this->get_parameter_or<float>("lc.historyKeyframeFitnessScore", historyKeyframeFitnessScore, 0.3);
        // 获取可视化参数值
        this->get_parameter_or<float>("visualize.globalMapVisualizationSearchRadius", globalMapVisualizationSearchRadius, 1e3);
        this->get_parameter_or<float>("visualize.globalMapVisualizationPoseDensity", globalMapVisualizationPoseDensity, 10.0);
        this->get_parameter_or<float>("visualize.globalMapVisualizationLeafSize", globalMapVisualizationLeafSize, 1.0);
        this->get_parameter_or<bool>("iktree.visulize_IkdtreeMap", visulize_IkdtreeMap, false);
        this->get_parameter_or<bool>("iktree.recontructKdTree", recontructKdTree, false);
        this->get_parameter_or<bool>("timing_log_en", timing_log_en, true);
        open_timing_logs();
        if (recontructKdTree) {
            RCLCPP_WARN(this->get_logger(),
                "iktree.recontructKdTree is ignored: the frontend odometry is no longer corrected by the backend.");
        }

        path.header.stamp = this->get_clock()->now();
        path.header.frame_id = odom_frame;
        sam_path.header.frame_id = map_frame;

        downSizeFilterCorner.setLeafSize(mappingCornerLeafSize, mappingCornerLeafSize, mappingCornerLeafSize);
        // downSizeFilterSurf.setLeafSize(mappingSurfLeafSize, mappingSurfLeafSize, mappingSurfLeafSize);
        downSizeFilterICP.setLeafSize(mappingSurfLeafSize, mappingSurfLeafSize, mappingSurfLeafSize);
        downSizeFilterSurroundingKeyPoses.setLeafSize(surroundingKeyframeDensity, surroundingKeyframeDensity, surroundingKeyframeDensity); // for surrounding key poses of scan-to-map optimization

        // ISAM2参数 
        gtsam::ISAM2Params parameters;
        parameters.relinearizeThreshold = 0.01;
        parameters.relinearizeSkip = 1;
        isam = new gtsam::ISAM2(parameters);

        // /*** variables definition ***/
        // int effect_feat_num = 0, frame_num = 0;
        // double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
        // bool flg_EKF_converged, EKF_stop_flg = 0;

        FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
        HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

        _featsArray.reset(new PointCloudXYZI());

        memset(point_selected_surf, true, sizeof(point_selected_surf));
        memset(res_last, -1000.0f, sizeof(res_last));
        downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
        downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
        memset(point_selected_surf, true, sizeof(point_selected_surf));
        memset(res_last, -1000.0f, sizeof(res_last));

        Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
        Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
        p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
        p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
        p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
        p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
        p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));

        fill(epsi, epsi+23, 0.001);
        kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

        /*** debug record ***/
        // FILE *fp;
        string pos_log_dir = root_dir + "/Log/pos_log.txt";
        fp = fopen(pos_log_dir.c_str(),"w");

        // ofstream fout_pre, fout_out, fout_dbg;
        fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
        fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
        fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
        if (fout_pre && fout_out)
            cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
        else
            cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

        /*** ROS subscribe initialization ***/
        if (p_pre->lidar_type == AVIA)
        {
            sub_pcl_livox_ = this->create_subscription<livox_ros_driver2::msg::CustomMsg>(lid_topic, 20, livox_pcl_cbk);
        }
        else
        {
            sub_pcl_pc_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(lid_topic, rclcpp::SensorDataQoS(), standard_pcl_cbk);
        }
        sub_imu_ = this->create_subscription<sensor_msgs::msg::Imu>(imu_topic, 10, imu_cbk);
        pubLaserCloudFull_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered", 20);
        pubLaserCloudFull_body_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered_body", 20);
        pubLaserCloudEffect_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_effected", 20);
        pubLaserCloudMap_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/Laser_map", 20);
        pubOdomAftMapped_ = this->create_publisher<nav_msgs::msg::Odometry>("/Odometry", 20);
        pubPath_ = this->create_publisher<nav_msgs::msg::Path>("/path", 20);
        pubSamPath_ = this->create_publisher<nav_msgs::msg::Path>("/sam_path", 20);
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        tf_map_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        map_save_srv_ = this->create_service<std_srvs::srv::Trigger>("map_save", std::bind(&LaserMappingNode::map_save_callback, this, std::placeholders::_1, std::placeholders::_2));

        frontend_thread_ = std::thread(&LaserMappingNode::frontendLoop, this);
        if (factor_graph_en) {
            backend_thread_ = std::thread(&LaserMappingNode::backendLoop, this);
        }
        if (factor_graph_en && loopClosureEnableFlag) {
            loop_thread_ = std::thread(&LaserMappingNode::loopClosureLoop, this);
            RCLCPP_INFO(this->get_logger(), "Loop closure thread started with frequency: %f Hz", loopClosureFrequency);
        }

        RCLCPP_INFO(this->get_logger(), "Node init finished.");
    }

    ~LaserMappingNode()
    {
        flg_exit = true;
        sig_buffer.notify_all();
        cv_backend.notify_all();
        if (frontend_thread_.joinable()) frontend_thread_.join();
        if (loop_thread_.joinable()) loop_thread_.join();
        if (backend_thread_.joinable()) backend_thread_.join();
        if (pcd_save_thread.joinable()) pcd_save_thread.join();

        if (pcd_save_en) {
            string pcd_path = string(ROOT_DIR) + "PCD/scans.pcd";
            saveOptimizedMap(pcd_path);
        }

        fout_out.close();
        fout_pre.close();
        fclose(fp);
        write_keyframes_csv();
        close_timing_logs();
    }

// 和回环检测有关的函数
private:
    /* 计算当前帧与上一关键帧的前端位姿变换，若变化太小则不设为关键帧 */
    bool saveKeyframe()
    {
        // 保存初始帧
        if (!has_last_frontend_kf_)
            return true;
        // 前一关键帧的前端位姿
        Eigen::Affine3f pre_pose = last_frontend_kf_pose_;
        // 当前帧位姿
        Eigen::Affine3f cur_pose = trans2Affine3f(transformTobeMapped);

        // 位置变换增量
        Eigen::Affine3f trans = pre_pose.inverse() * cur_pose;
        float x, y, z, roll, pitch, yaw;
        pcl::getTranslationAndEulerAngles(trans, x, y, z, roll, pitch, yaw); // 获取上一帧位姿相对当前帧位姿的变换
        
        // 旋转和平移量小于阈值则不设为关键帧
        if (abs(roll) < surroundingkeyframeAddingAngleThreshold && 
            abs(pitch) < surroundingkeyframeAddingAngleThreshold && 
            abs(yaw) < surroundingkeyframeAddingAngleThreshold && 
            sqrt(x * x + y * y + z * z) < surroundingkeyframeAddingDistThreshold)
            return false;
        return true;
    }

    static gtsam::Pose3 poseFromState(const state_ikfom &s)
    {
        return gtsam::Pose3(gtsam::Rot3(s.rot.matrix()), gtsam::Point3(s.pos(0), s.pos(1), s.pos(2)));
    }

    // 前端：满足关键帧条件时，把位姿、协方差、点云写入队列
    void maybeEnqueueKeyframe()
    {
        current_is_keyframe = 0;
        if (!factor_graph_en)
            return;
        update_curpose(state_point);
        if (!saveKeyframe())
            return;

        KeyFrame kf_msg;
        kf_msg.id = next_keyframe_id_++;
        kf_msg.time = lidar_end_time;
        kf_msg.pose_odom = poseFromState(state_point);
        kf_msg.cov = currentPoseCovarianceGtsam();
        kf_msg.cloud.reset(new PointCloudXYZI());
        pcl::copyPointCloud(*feats_undistort, *kf_msg.cloud);
        kf_msg.T_b_lidar = Eigen::Isometry3d::Identity();
        kf_msg.T_b_lidar.linear() = state_point.offset_R_L_I.matrix();
        kf_msg.T_b_lidar.translation() = state_point.offset_T_L_I;
        kf_msg.t_enqueue = steady_now_sec();

        last_frontend_kf_pose_ = trans2Affine3f(transformTobeMapped);
        has_last_frontend_kf_ = true;
        current_is_keyframe = 1;

        {
            std::lock_guard<std::mutex> lock(mtx_kf_queue);
            keyframe_queue.push_back(std::move(kf_msg));
        }
        cv_backend.notify_one();
    }

    //回环检测三大要素
    // 1.设置最小时间差，太近没必要
    // 2.控制回环的频率，避免频繁检测，每检测一次，就做一次等待
    // 3.根据当前最小距离重新计算等待时间
    bool detectLoopClosureDistance(int *latestID, int *closestID)
    {
        // RCLCPP_INFO(this->get_logger(), "Loop detection started.");
        // 当前关键帧
        int loopKeyCur = copy_cloudKeyPoses3D->size() - 1;
        int loopKeyPre = -1;

        // 当前帧已经添加过闭环对应关系，不再继续添加
        auto it = loopIndexContainer.find(loopKeyCur);
        if (it != loopIndexContainer.end())
            return false;
        // 在历史关键帧中查找与当前帧距离最近的关键帧集合
        std::vector<int> pointSearchIndLoop; // 存储最近邻关键帧索引
        std::vector<float> pointSearchSqDisLoop; // 存储最近邻关键帧距离
        kdtreeHistoryKeyPoses->setInputCloud(copy_cloudKeyPoses3D); // 历史关键帧构建kdtree
        kdtreeHistoryKeyPoses->radiusSearch(copy_cloudKeyPoses3D->back(), historyKeyframeSearchRadius, pointSearchIndLoop, pointSearchSqDisLoop, 0); 
        // 在候选关键帧集合，找到与当前帧时间间隔较远的关键帧，设为匹配帧
        for (int i = 0; i < (int)pointSearchIndLoop.size(); ++i)
        {
            int id = pointSearchIndLoop[i]; 
            if (abs(copy_cloudKeyPoses6D->points[id].time - copy_cloudKeyPoses6D->back().time) > historyKeyframeSearchTimeDiff)
            {
                loopKeyPre = id;
                break;
            }
        }
        if (loopKeyPre == -1 || loopKeyCur == loopKeyPre)
            return false;
        *latestID = loopKeyCur;
        *closestID = loopKeyPre;
        RCLCPP_INFO(this->get_logger(), "Find loop clousre frame: %d - %d", loopKeyPre, loopKeyCur);
        return true;
    }

    // 提取key索引的关键帧前后相邻若干帧的关键帧特征点集合，降采样
    void loopFindNearKeyframes(pcl::PointCloud<PointType>::Ptr &nearKeyframes, const int &key, const int &searchNum)
    {
        // 提取key索引的关键帧前后相邻若干帧的关键帧特征点集合
        nearKeyframes->clear();
        int cloudSize = copy_cloudKeyPoses6D->size();
        auto surfcloud_keyframes_size = loop_surf_snapshot_.size();
        for (int i = -searchNum; i <= searchNum; ++i)
        {
            int keyNear = key + i;
            if (keyNear < 0 || keyNear >= cloudSize)
                continue;
            if (keyNear < 0 || keyNear >= (int)surfcloud_keyframes_size)
                continue;
            
            // 注意：cloudKeyPoses6D 存储的是 T_w_b , 而点云是lidar系下的，构建icp的submap时，需要通过外参数T_b_lidar 转换 , 参考pointBodyToWorld 的转换
            *nearKeyframes += *transformPointCloud(loop_surf_snapshot_[keyNear], &copy_cloudKeyPoses6D->points[keyNear], loop_extrinsic_snapshot_[keyNear]);
        }

        if (nearKeyframes->empty())
            return;
        // 降采样
        pcl::PointCloud<PointType>::Ptr cloud_temp(new pcl::PointCloud<PointType>());
        downSizeFilterICP.setInputCloud(nearKeyframes);
        downSizeFilterICP.filter(*cloud_temp);
        *nearKeyframes = *cloud_temp;
    }

    void performLoopClosure()
    {
        mtx.lock();
        if (cloudKeyPoses3D->points.empty())
        {
            mtx.unlock();
            return;
        }
        *copy_cloudKeyPoses3D = *cloudKeyPoses3D;
        *copy_cloudKeyPoses6D = *cloudKeyPoses6D;
        loop_surf_snapshot_ = surfCloudKeyFrames;
        loop_extrinsic_snapshot_ = keyframe_T_b_lidar;
        mtx.unlock();

        // 当前关键帧索引，候选闭环匹配帧索引
        int loopKeyCur;
        int loopKeyPre;
        // 在历史关键帧中查找与当前关键帧距离最近的关键帧集合，选择时间相隔较远的一帧作为候选闭环帧
        if (!detectLoopClosureDistance(&loopKeyCur, &loopKeyPre))
        {
            return;
        }   
        // 提取
        pcl::PointCloud<PointType>::Ptr cureKeyframeCloud(new pcl::PointCloud<PointType>()); // cue keyframe
        pcl::PointCloud<PointType>::Ptr prevKeyframeCloud(new pcl::PointCloud<PointType>()); // history keyframe submap
        {
            // 提取当前关键帧特征点集合，降采样
            loopFindNearKeyframes(cureKeyframeCloud, loopKeyCur, 0); // 将cur keyframe 转换到world系下
            // 提取闭环匹配关键帧前后相邻若干帧的关键帧特征点集合，降采样
            loopFindNearKeyframes(prevKeyframeCloud, loopKeyPre, historyKeyframeSearchNum); // 
            // 发布闭环匹配关键帧局部map
            // if (pubHistoryKeyFrames.getNumSubscribers() != 0)
            //     publishCloud(&pubHistoryKeyFrames, prevKeyframeCloud, timeLaserInfoStamp, odometryFrame);
        }
        // ICP Settings
        pcl::IterativeClosestPoint<PointType, PointType> icp;
        icp.setMaxCorrespondenceDistance(150); // giseop , use a value can cover 2*historyKeyframeSearchNum range in meter
        icp.setMaximumIterations(100);
        icp.setTransformationEpsilon(1e-6);
        icp.setEuclideanFitnessEpsilon(1e-6);
        icp.setRANSACIterations(0);

        // scan-to-map，调用icp匹配
        icp.setInputSource(cureKeyframeCloud);
        icp.setInputTarget(prevKeyframeCloud);
        pcl::PointCloud<PointType>::Ptr unused_result(new pcl::PointCloud<PointType>());
        double icp_t0 = steady_now_sec();
        icp.align(*unused_result);
        double icp_ms = (steady_now_sec() - icp_t0) * 1000.0;

        // 未收敛，或者匹配不够好
        if (icp.hasConverged() == false || icp.getFitnessScore() > historyKeyframeFitnessScore)
        {
            RCLCPP_INFO(this->get_logger(), "未收敛，或者匹配不够好");
            if (timing_loop_fp) { fprintf(timing_loop_fp, "%d,%d,%.3f,0\n", loopKeyCur, loopKeyPre, icp_ms); fflush(timing_loop_fp); }
            return;
        }
        if (timing_loop_fp) { fprintf(timing_loop_fp, "%d,%d,%.3f,1\n", loopKeyCur, loopKeyPre, icp_ms); fflush(timing_loop_fp); }
        
        std::cout << "icp success; icp fitness score " << icp.getFitnessScore() << endl;

        // 发布当前关键帧经过闭环优化后的位姿变换只会的特征点云
        // if (pubIcpKeyFrames.getNumSubscribers() != 0)
        // {
        //     pcl::PointCloud<PointType>::Ptr closed_cloud(new pcl::PointCloud<PointType>());
        //     pcl::transformPointCloud(*cureKeyframeCloud, *closed_cloud, icp.getFinalTransformation());
        //     publishCloud(&pubIcpKeyFrames, closed_cloud, timeLaserInfoStamp, odometryFrame);
        // }

        // 闭环优化得到的当前关键帧与闭环匹配关键帧之间的位姿变换
        float x, y, z, roll, pitch, yaw;
        Eigen::Affine3f correctionLidarFrame;
        correctionLidarFrame = icp.getFinalTransformation();

        // 闭环优化前当前帧的位姿
        Eigen::Affine3f tWrong = pclPointToAffine3f(copy_cloudKeyPoses6D->points[loopKeyCur]);
        // // 闭环优化后的当前帧的位姿
        Eigen::Affine3f tCorrect = correctionLidarFrame * tWrong;
        pcl::getTranslationAndEulerAngles(tCorrect, x, y, z, roll, pitch, yaw);// 获取上一帧相对当前帧的位置
        gtsam::Pose3 poseFrom = gtsam::Pose3(gtsam::Rot3::RzRyRx(roll, pitch, yaw), gtsam::Point3(x, y, z));
        // 闭环匹配帧的位姿
        gtsam::Pose3 poseTo = pclPointTogtsamPose3(copy_cloudKeyPoses6D->points[loopKeyPre]);
        gtsam::Vector Vector6(6);
        float noiseScore = icp.getFitnessScore(); // 闭环icp 噪声
        Vector6 << noiseScore, noiseScore, noiseScore, noiseScore, noiseScore, noiseScore;
        gtsam::noiseModel::Diagonal::shared_ptr constraintNoise = gtsam::noiseModel::Diagonal::Variances(Vector6);
        std::cout << "loopNoiseQueue   =   " << noiseScore << std::endl;

        // 添加闭环因子需要的数据
        mtx.lock();
        loopIndexQueue.push_back(make_pair(loopKeyCur, loopKeyPre));
        loopPoseQueue.push_back(poseFrom.between(poseTo));
        loopNoiseQueue.push_back(constraintNoise);
        mtx.unlock();
        cv_backend.notify_one();

        loopIndexContainer[loopKeyCur] = loopKeyPre; // 使用hash map 存储回环对，仅回环线程访问
    }

    void loopClosureLoop()
    {
        const double period = (loopClosureFrequency > 1e-3) ? (1.0 / loopClosureFrequency) : 1.0;
        while (!flg_exit)
        {
            performLoopClosure();
            auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(period);
            while (!flg_exit && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

// 和图优化有关的函数
private:
    // FAST-LIO2 的 P 中位置误差在世界系、旋转误差在机体系。
    // GTSAM Pose3 切空间是右扰动，顺序 (rx, ry, rz, x, y, z)，位置分量在机体系。
    Eigen::Matrix<double, 6, 6> currentPoseCovarianceGtsam() const
    {
        const auto covariance = kf.get_P();
        const Eigen::Matrix3d rotation = state_point.rot.matrix();
        const Eigen::Matrix3d position_block = covariance.block<3, 3>(0, 0);
        const Eigen::Matrix3d position_rotation = covariance.block<3, 3>(0, 3);
        const Eigen::Matrix3d rotation_position = covariance.block<3, 3>(3, 0);
        const Eigen::Matrix3d rotation_block = covariance.block<3, 3>(3, 3);

        Eigen::Matrix<double, 6, 6> pose_covariance;
        pose_covariance.block<3, 3>(0, 0) = rotation_block;
        pose_covariance.block<3, 3>(0, 3) = rotation_position * rotation;
        pose_covariance.block<3, 3>(3, 0) = rotation.transpose() * position_rotation;
        pose_covariance.block<3, 3>(3, 3) = rotation.transpose() * position_block * rotation;
        return pose_covariance;
    }

    Eigen::Matrix<double, 6, 6> regularizePoseCovariance(
        const Eigen::Matrix<double, 6, 6> &covariance) const
    {
        const Eigen::Matrix<double, 6, 6> symmetric =
            0.5 * (covariance + covariance.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(symmetric);
        Eigen::Matrix<double, 6, 1> eigenvalues = solver.eigenvalues();
        for (int i = 0; i < eigenvalues.size(); ++i) {
            if (eigenvalues(i) < 1e-8) {
                eigenvalues(i) = 1e-8;
            }
        }
        return solver.eigenvectors() * eigenvalues.asDiagonal() *
               solver.eigenvectors().transpose();
    }

    // 添加激光里程计因子。相对位姿来自前端里程计，初值来自上一个关键帧的优化位姿。
    void add_odom_factor(const KeyFrame &kf_in)
    {
        if (cloudKeyPoses3D->points.empty())
        {
            gtsam::noiseModel::Diagonal::shared_ptr priorNoise = gtsam::noiseModel::Diagonal::Variances((gtsam::Vector(6) <<1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12).finished());
            gtSAMgraph.add(gtsam::PriorFactor<gtsam::Pose3>(0, kf_in.pose_odom, priorNoise));
            initialEstimate.insert(0, kf_in.pose_odom);
        }
        else
        {
            gtsam::Pose3 prevOdom = keyframe_pose_odom.back();
            gtsam::Matrix66 jacobian_prev;
            gtsam::Matrix66 jacobian_curr;
            const gtsam::Pose3 relative_pose = prevOdom.between(kf_in.pose_odom, jacobian_prev, jacobian_curr);
            const Eigen::Matrix<double, 6, 6> covariance_rel = regularizePoseCovariance(
                odom_cov_scale_ * (
                    jacobian_prev * last_kf_pose_cov_ * jacobian_prev.transpose() +
                    jacobian_curr * kf_in.cov * jacobian_curr.transpose()));
            const auto odometryNoise = gtsam::noiseModel::Gaussian::Covariance(covariance_rel);
            const int prev_id = static_cast<int>(cloudKeyPoses3D->size()) - 1;
            gtsam::Pose3 prevOpt = isamCurrentEstimate.at<gtsam::Pose3>(prev_id);
            gtSAMgraph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                prev_id, prev_id + 1, relative_pose, odometryNoise));
            initialEstimate.insert(prev_id + 1, prevOpt.compose(relative_pose));
        }
    }

    void add_loop_factor()
    {
        std::lock_guard<std::mutex> lock(mtx);
        if (loopIndexQueue.empty())
            return;

        if (loopPoseQueue.size() != loopIndexQueue.size() || loopNoiseQueue.size() != loopIndexQueue.size()) {
            RCLCPP_ERROR(this->get_logger(), "Loop queue sizes are inconsistent!");
            loopIndexQueue.clear();
            loopPoseQueue.clear();
            loopNoiseQueue.clear();
            return;
        }

        RCLCPP_INFO(this->get_logger(), "Adding Loop Constraints...");

        for (int i = 0; i < (int)loopIndexQueue.size(); ++i)
        {
            int indexFrom = loopIndexQueue[i].first;
            int indexTo = loopIndexQueue[i].second;
            gtsam::Pose3 poseBetween = loopPoseQueue[i];
            gtsam::noiseModel::Diagonal::shared_ptr noiseModelBetween = loopNoiseQueue[i];
            gtSAMgraph.add(gtsam::BetweenFactor<gtsam::Pose3>(indexFrom, indexTo, poseBetween, noiseModelBetween));
        }

        loopIndexQueue.clear();
        loopPoseQueue.clear();
        loopNoiseQueue.clear();
        aLoopIsClosed = true;
    }

    void processBackendKeyframe(const KeyFrame &kf_in)
    {
        double queue_wait_ms = (steady_now_sec() - kf_in.t_enqueue) * 1000.0;
        double opt_t0 = steady_now_sec();

        add_odom_factor(kf_in);
        last_kf_pose_cov_ = kf_in.cov;
        add_loop_factor();
        int loop_added = aLoopIsClosed ? 1 : 0;

        isam->update(gtSAMgraph, initialEstimate);
        isam->update();

        if (aLoopIsClosed == true)
        {
            isam->update();
            isam->update();
            isam->update();
            isam->update();
            isam->update();
        }
        gtSAMgraph.resize(0);
        initialEstimate.clear();
        double optimize_ms = (steady_now_sec() - opt_t0) * 1000.0;

        isamCurrentEstimate = isam->calculateEstimate();
        gtsam::Pose3 latestEstimate = isamCurrentEstimate.at<gtsam::Pose3>(isamCurrentEstimate.size() - 1);

        PointType thisPose3D;
        PointTypePose thisPose6D;
        thisPose3D.x = latestEstimate.translation().x();
        thisPose3D.y = latestEstimate.translation().y();
        thisPose3D.z = latestEstimate.translation().z();
        thisPose3D.intensity = cloudKeyPoses3D->size();
        thisPose6D.x = thisPose3D.x;
        thisPose6D.y = thisPose3D.y;
        thisPose6D.z = thisPose3D.z;
        thisPose6D.intensity = thisPose3D.intensity;
        thisPose6D.roll = latestEstimate.rotation().roll();
        thisPose6D.pitch = latestEstimate.rotation().pitch();
        thisPose6D.yaw = latestEstimate.rotation().yaw();
        thisPose6D.time = kf_in.time;

        {
            std::lock_guard<std::mutex> lock(mtx);
            cloudKeyPoses3D->push_back(thisPose3D);
            cloudKeyPoses6D->push_back(thisPose6D);
            surfCloudKeyFrames.push_back(kf_in.cloud);
            keyframe_T_b_lidar.push_back(kf_in.T_b_lidar);
            keyframe_pose_odom.push_back(kf_in.pose_odom);
        }

        if (timing_backend_fp)
        {
            fprintf(timing_backend_fp, "%d,%.3f,%.3f,0.000,%d\n", kf_in.id, queue_wait_ms, optimize_ms, loop_added);
            fflush(timing_backend_fp);
        }

        updateSamPath(thisPose6D);
        correctPoses();
        updateMapOdom(latestEstimate, kf_in.pose_odom);
        if (sam_path_en)
            publish_sam_path(pubSamPath_, kf_in.time);
    }

    void updateMapOdom(const gtsam::Pose3 &pose_opt, const gtsam::Pose3 &pose_odom)
    {
        gtsam::Pose3 correction = pose_opt.compose(pose_odom.inverse());
        std::lock_guard<std::mutex> lock(mtx_map_odom);
        T_map_odom = correction;
    }

    void publishMapOdom()
    {
        double stamp = frontend_latest_stamp.load();
        if (stamp <= 0.0)
            return;
        gtsam::Pose3 correction;
        {
            std::lock_guard<std::mutex> lock(mtx_map_odom);
            correction = T_map_odom;
        }
        geometry_msgs::msg::TransformStamped trans;
        trans.header.stamp = get_ros_time(stamp);
        trans.header.frame_id = map_frame;
        trans.child_frame_id = odom_frame;
        trans.transform.translation.x = correction.translation().x();
        trans.transform.translation.y = correction.translation().y();
        trans.transform.translation.z = correction.translation().z();
        gtsam::Quaternion q = correction.rotation().toQuaternion();
        trans.transform.rotation.w = q.w();
        trans.transform.rotation.x = q.x();
        trans.transform.rotation.y = q.y();
        trans.transform.rotation.z = q.z();
        tf_map_broadcaster_->sendTransform(trans);
    }

    void backendLoop()
    {
        while (true)
        {
            std::deque<KeyFrame> batch;
            {
                std::unique_lock<std::mutex> lock(mtx_kf_queue);
                cv_backend.wait_for(lock, std::chrono::milliseconds(50), [] {
                    return flg_exit.load() || !keyframe_queue.empty();
                });
                batch.swap(keyframe_queue);
            }

            for (const KeyFrame &kf_in : batch)
                processBackendKeyframe(kf_in);

            // 回环约束可能在没有新关键帧时到达，单独消化一次
            if (batch.empty())
            {
                bool pending_loop = false;
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    pending_loop = !loopIndexQueue.empty();
                }
                if (pending_loop && !cloudKeyPoses3D->points.empty())
                {
                    add_loop_factor();
                    if (aLoopIsClosed)
                    {
                        isam->update(gtSAMgraph, initialEstimate);
                        for (int i = 0; i < 6; ++i) isam->update();
                        gtSAMgraph.resize(0);
                        initialEstimate.clear();
                        isamCurrentEstimate = isam->calculateEstimate();
                        correctPoses();
                        gtsam::Pose3 latest = isamCurrentEstimate.at<gtsam::Pose3>(isamCurrentEstimate.size() - 1);
                        updateMapOdom(latest, keyframe_pose_odom.back());
                        if (sam_path_en)
                            publish_sam_path(pubSamPath_, keyframe_pose_odom.empty() ? 0.0 : cloudKeyPoses6D->back().time);
                    }
                }
            }

            publishMapOdom();

            if (flg_exit)
            {
                std::lock_guard<std::mutex> lock(mtx_kf_queue);
                if (keyframe_queue.empty())
                    break;
            }
        }
    }

    /* 将 state_ikfom 当前位姿赋给 transformTobeMapped */
    void update_curpose(state_ikfom cur_state)
    {
        //  欧拉角是没有群的性质，所以从SO3还是一般的rotation matrix 转换过来的结果一样
        Eigen::Vector3d eulerAngle = cur_state.rot.matrix().eulerAngles(2,1,0);        //  yaw pitch roll  单位：弧度    
        transformTobeMapped[0] = eulerAngle(2);                // roll  使用 eulerAngles(2,1,0) 方法时，顺序是 ypr
        transformTobeMapped[1] = eulerAngle(1);                // pitch
        transformTobeMapped[2] = eulerAngle(0);                // yaw
        transformTobeMapped[3] = cur_state.pos(0);          // x
        transformTobeMapped[4] = cur_state.pos(1);          // y
        transformTobeMapped[5] = cur_state.pos(2);          // z
    }

    void correctPoses()
    {
        if (cloudKeyPoses3D -> points.empty())
            return;
        
        if (aLoopIsClosed == true)
        {
            RCLCPP_INFO(this->get_logger(), "Correcting poses...");
            sam_path.poses.clear();
            int numPoses = isamCurrentEstimate.size();
            std::lock_guard<std::mutex> lock(mtx);
            for (int i = 0; i < numPoses; ++i)
            {
                cloudKeyPoses3D -> points[i].x = isamCurrentEstimate.at<gtsam::Pose3>(i).translation().x();
                cloudKeyPoses3D -> points[i].y = isamCurrentEstimate.at<gtsam::Pose3>(i).translation().y();
                cloudKeyPoses3D -> points[i].z = isamCurrentEstimate.at<gtsam::Pose3>(i).translation().z();

                cloudKeyPoses6D -> points[i].x = cloudKeyPoses3D->points[i].x;
                cloudKeyPoses6D -> points[i].y = cloudKeyPoses3D->points[i].y;
                cloudKeyPoses6D -> points[i].z = cloudKeyPoses3D->points[i].z;
                cloudKeyPoses6D -> points[i].roll = isamCurrentEstimate.at<gtsam::Pose3>(i).rotation().roll();
                cloudKeyPoses6D -> points[i].pitch = isamCurrentEstimate.at<gtsam::Pose3>(i).rotation().pitch();
                cloudKeyPoses6D -> points[i].yaw = isamCurrentEstimate.at<gtsam::Pose3>(i).rotation().yaw();

                updateSamPath(cloudKeyPoses6D->points[i]);
            }
            aLoopIsClosed = false;
        }
    }

private:
    // 将点云从激光雷达坐标系变换到世界坐标系。T_b_lidar 由关键帧自带，不读前端 state_point。
    pcl::PointCloud<PointType>::Ptr transformPointCloud(pcl::PointCloud<PointType>::Ptr cloudIn, PointTypePose *transformIn,
                                                        const Eigen::Isometry3d &T_b_lidar)
    {
        if (!cloudIn || cloudIn->empty() || !transformIn) {
            return pcl::PointCloud<PointType>::Ptr(new pcl::PointCloud<PointType>());
        }

        pcl::PointCloud<PointType>::Ptr cloudOut(new pcl::PointCloud<PointType>());
        const int cloudSize = cloudIn->size();
        cloudOut->resize(cloudSize);

        Eigen::Affine3f T_w_b_affine = pcl::getTransformation(
            transformIn->x, transformIn->y, transformIn->z,
            transformIn->roll, transformIn->pitch, transformIn->yaw
        );
        
        Eigen::Isometry3d T_w_b = Eigen::Isometry3d::Identity();
        T_w_b.matrix() = T_w_b_affine.matrix().cast<double>();

        Eigen::Isometry3d T_w_lidar = T_w_b * T_b_lidar;

        // 使用OpenMP并行处理点云变换，提高计算效率
        // 注意：需要确保numberOfCores变量已定义
        #pragma omp parallel for num_threads(omp_get_max_threads())
        for (int i = 0; i < cloudSize; ++i)
        {
            const auto &pointFrom = cloudIn->points[i];
            
            // 应用齐次变换矩阵进行坐标变换
            // 使用变换矩阵的线性部分和平移部分进行计算
            const double x = pointFrom.x;
            const double y = pointFrom.y;
            const double z = pointFrom.z;
            
            // 计算变换后的坐标
            cloudOut->points[i].x = T_w_lidar(0, 0) * x + T_w_lidar(0, 1) * y + T_w_lidar(0, 2) * z + T_w_lidar(0, 3);
            cloudOut->points[i].y = T_w_lidar(1, 0) * x + T_w_lidar(1, 1) * y + T_w_lidar(1, 2) * z + T_w_lidar(1, 3);
            cloudOut->points[i].z = T_w_lidar(2, 0) * x + T_w_lidar(2, 1) * y + T_w_lidar(2, 2) * z + T_w_lidar(2, 3);
            
            // 保留原始强度信息
            cloudOut->points[i].intensity = pointFrom.intensity;
        }
        
        return cloudOut;
    }

    // 用后端最终优化位姿，把关键帧点云拼到 map 坐标系并写 PCD。
    void saveOptimizedMap(const string &path)
    {
        pcl::PointCloud<PointTypePose>::Ptr poses(new pcl::PointCloud<PointTypePose>());
        std::vector<pcl::PointCloud<PointType>::Ptr> clouds;
        std::vector<Eigen::Isometry3d> extrinsics;
        {
            std::lock_guard<std::mutex> lock(mtx);
            *poses = *cloudKeyPoses6D;
            clouds = surfCloudKeyFrames;
            extrinsics = keyframe_T_b_lidar;
        }

        pcl::PointCloud<PointType>::Ptr merged(new pcl::PointCloud<PointType>());
        const size_t n = std::min(poses->size(), std::min(clouds.size(), extrinsics.size()));
        for (size_t i = 0; i < n; ++i)
            *merged += *transformPointCloud(clouds[i], &poses->points[i], extrinsics[i]);

        pcl::PointCloud<PointType>::Ptr output = merged;
        if (map_leaf_size > 0.0 && !merged->empty())
        {
            output.reset(new pcl::PointCloud<PointType>());
            // 按 100 m 的 xy 分块降采样，避免整图 VoxelGrid 体素索引溢出
            std::map<std::pair<int, int>, pcl::PointCloud<PointType>::Ptr> tiles;
            for (const auto &pt : merged->points)
            {
                int ix = static_cast<int>(std::floor(pt.x / 100.0));
                int iy = static_cast<int>(std::floor(pt.y / 100.0));
                auto &tile = tiles[{ix, iy}];
                if (!tile) tile.reset(new pcl::PointCloud<PointType>());
                tile->push_back(pt);
            }
            pcl::VoxelGrid<PointType> voxel;
            voxel.setLeafSize(map_leaf_size, map_leaf_size, map_leaf_size);
            for (auto &kv : tiles)
            {
                pcl::PointCloud<PointType> filtered;
                voxel.setInputCloud(kv.second);
                voxel.filter(filtered);
                *output += filtered;
            }
        }

        std::filesystem::path out_path(path);
        if (out_path.has_parent_path())
            std::filesystem::create_directories(out_path.parent_path());
        pcl::PCDWriter writer;
        writer.writeBinary(path, *output);
        RCLCPP_INFO(this->get_logger(), "Saved optimized map to %s (%zu points)",
                    std::filesystem::absolute(out_path).string().c_str(), output->size());
    }

// 和闭环检测有关的参数


// 和图优化有关的参数
private:
    Eigen::Matrix<double, 6, 6> last_kf_pose_cov_ = Eigen::Matrix<double, 6, 6>::Identity();
    double odom_cov_scale_ = 1.0;


private:
    void frontendLoop()
    {
        while (!flg_exit)
        {
            {
                std::unique_lock<std::mutex> lock(mtx_buffer);
                sig_buffer.wait_for(lock, std::chrono::milliseconds(50));
            }
            while (!flg_exit)
            {
                bool synced = false;
                {
                    std::lock_guard<std::mutex> lock(mtx_buffer);
                    synced = sync_packages(Measures);
                }
                if (!synced)
                    break;
                processSyncedScan();
            }
        }
    }

    void processSyncedScan()
    {
        {
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                return;
            }

            double t0,t1,t2,t3,t4,t5,match_start, solve_start, svd_time;

            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            svd_time   = 0;
            t0 = omp_get_wtime();

            p_imu->Process(Measures, kf, feats_undistort);
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;

            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                RCLCPP_WARN(this->get_logger(), "No point, skip this scan!\n");
                return;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            /*** Segment the map in lidar FOV ***/
            lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            t1 = omp_get_wtime();
            feats_down_size = feats_down_body->points.size();
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                RCLCPP_INFO(this->get_logger(), "Initialize the map kdtree");
                if(feats_down_size > 5)
                {
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    ikdtree.Build(feats_down_world->points);
                }
                return;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5)
            {
                RCLCPP_WARN(this->get_logger(), "No point, skip this scan!\n");
                return;
            }
            
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            if(0) // If you need to see map point, change to "if(1)"
            {
                PointVector ().swap(ikdtree.PCL_Storage);
                ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
                featsFromMap->clear();
                featsFromMap->points = ikdtree.PCL_Storage;
            }

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();
            
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            kf.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);
            state_point = kf.get_x();
            euler_cur = SO3ToEuler(state_point.rot);
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();

            frontend_latest_stamp.store(lidar_end_time);
            maybeEnqueueKeyframe();

            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped_, tf_broadcaster_);

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            map_incremental();
            t5 = omp_get_wtime();
            
            /******* Publish points *******/
            if (path_en)                         publish_path(pubPath_);
            if (scan_pub_en)      publish_frame_world(pubLaserCloudFull_);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body_);
            if (effect_pub_en) publish_effect_world(pubLaserCloudEffect_);
            if (map_pub_en)
            {
                double now = steady_now_sec();
                if (now - last_map_pub_time_ >= 1.0)
                {
                    publish_map(pubLaserCloudMap_);
                    last_map_pub_time_ = now;
                }
            }

            if (timing_frontend_fp)
            {
                double done = steady_now_sec();
                fprintf(timing_frontend_fp, "%.6f,%.3f,%.3f,%d,0.000,%.6f,%.6f,%.6f\n",
                        lidar_end_time, (done - t0) * 1000.0, (done - current_scan_arrival) * 1000.0,
                        current_is_keyframe,
                        state_point.pos(0), state_point.pos(1), state_point.pos(2));
                fflush(timing_frontend_fp);
            }

            /*** Debug variables ***/
            if (runtime_pos_log)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size()<<endl;
                dump_lio_state_to_log(fp);
            }
        }
    }

    void map_save_callback(std_srvs::srv::Trigger::Request::ConstSharedPtr req, std_srvs::srv::Trigger::Response::SharedPtr res)
    {
        (void)req;
        if (!pcd_save_en)
        {
            res->success = false;
            res->message = "Map save disabled.";
            return;
        }
        if (pcd_saving.exchange(true))
        {
            res->success = false;
            res->message = "Map save already in progress.";
            return;
        }
        if (pcd_save_thread.joinable())
            pcd_save_thread.join();

        string path = map_file_path;
        string abs_path = std::filesystem::absolute(path).string();
        pcd_save_thread = std::thread([this, path]() {
            saveOptimizedMap(path);
            pcd_saving = false;
        });
        res->success = true;
        res->message = "saving to " + abs_path;
    }

private:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_body_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubSamPath_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_pcl_pc_;
    rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr sub_pcl_livox_;

    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_map_broadcaster_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr map_save_srv_;

    std::thread frontend_thread_;
    std::thread backend_thread_;
    std::thread loop_thread_;

    bool has_last_frontend_kf_ = false;
    Eigen::Affine3f last_frontend_kf_pose_ = Eigen::Affine3f::Identity();
    int next_keyframe_id_ = 0;
    double last_map_pub_time_ = 0.0;

    std::vector<pcl::PointCloud<PointType>::Ptr> loop_surf_snapshot_;
    std::vector<Eigen::Isometry3d> loop_extrinsic_snapshot_;

    bool effect_pub_en = false, map_pub_en = false;
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    double epsi[23] = {0.001};

    FILE *fp;
    ofstream fout_pre, fout_out, fout_dbg;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    signal(SIGINT, SigHandle);

    rclcpp::spin(std::make_shared<LaserMappingNode>());

    if (rclcpp::ok())
        rclcpp::shutdown();

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
