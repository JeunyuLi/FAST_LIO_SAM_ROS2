import os.path

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.conditions import IfCondition

from launch_ros.actions import Node


def _optional_bool(context, name):
    value = LaunchConfiguration(name).perform(context).strip().lower()
    if value == '':
        return None
    if value not in ('true', 'false'):
        raise RuntimeError(
            f"launch argument '{name}' must be true, false, or empty, got '{value}'")
    return value == 'true'


def launch_setup(context, *args, **kwargs):
    overrides = {}
    factor_graph_en = _optional_bool(context, 'factor_graph_en')
    loop_closure_en = _optional_bool(context, 'loop_closure_en')
    if factor_graph_en is not None:
        overrides['factor_graph.factor_graph_en'] = factor_graph_en
    if loop_closure_en is not None:
        overrides['lc.loopClosureEnableFlag'] = loop_closure_en

    parameters = [
        PathJoinSubstitution([
            LaunchConfiguration('config_path'),
            LaunchConfiguration('config_file'),
        ]),
        {'use_sim_time': LaunchConfiguration('use_sim_time')},
    ]
    if overrides:
        parameters.append(overrides)

    fast_lio_node = Node(
        package='fast_lio_sam',
        executable='fastlio_mapping',
        parameters=parameters,
        output='screen'
    )
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_cfg')],
        condition=IfCondition(LaunchConfiguration('rviz'))
    )
    return [fast_lio_node, rviz_node]


def generate_launch_description():
    package_path = get_package_share_directory('fast_lio_sam')
    default_config_path = os.path.join(package_path, 'config')
    default_rviz_config_path = os.path.join(
        package_path, 'rviz', 'fast_lio_sam.rviz')

    declare_use_sim_time_cmd = DeclareLaunchArgument(
        'use_sim_time', default_value='false',
        description='Use simulation (Gazebo) clock if true'
    )
    declare_config_path_cmd = DeclareLaunchArgument(
        'config_path', default_value=default_config_path,
        description='Yaml config file path'
    )
    decalre_config_file_cmd = DeclareLaunchArgument(
        'config_file', default_value='mid360.yaml',
        description='Config file'
    )
    declare_rviz_cmd = DeclareLaunchArgument(
        'rviz', default_value='true',
        description='Use RViz to monitor results'
    )
    declare_rviz_config_path_cmd = DeclareLaunchArgument(
        'rviz_cfg', default_value=default_rviz_config_path,
        description='RViz config file path'
    )
    declare_factor_graph_en_cmd = DeclareLaunchArgument(
        'factor_graph_en', default_value='',
        description='Override factor_graph.factor_graph_en: true, false, or empty to keep yaml'
    )
    declare_loop_closure_en_cmd = DeclareLaunchArgument(
        'loop_closure_en', default_value='',
        description='Override lc.loopClosureEnableFlag: true, false, or empty to keep yaml'
    )

    ld = LaunchDescription()
    ld.add_action(declare_use_sim_time_cmd)
    ld.add_action(declare_config_path_cmd)
    ld.add_action(decalre_config_file_cmd)
    ld.add_action(declare_rviz_cmd)
    ld.add_action(declare_rviz_config_path_cmd)
    ld.add_action(declare_factor_graph_en_cmd)
    ld.add_action(declare_loop_closure_en_cmd)
    ld.add_action(OpaqueFunction(function=launch_setup))
    return ld
