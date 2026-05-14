# from typing import Callable
# import py_trees
# from py_trees.common import Status
# from py_trees.composites import Selector, Sequence
# from py_trees.behaviour import Behaviour
# from py_trees.behaviours import Success, Failure
# from rtg_common_package.data_objects.api_msg import ApiMsg, CurrentAction
# from rtg_common_package.data_objects.api_msg import RtgAction
# from rtg_common_package.data_objects.enums.rtg_enum import (
#     ActionModeEnum,
#     ActionTypeEnum,
#     RtgActionStatusEnum,
#     RtgMoveStepEnum,
# )
# from rtg_main_package.service.work_flow_context import RtgWorkFlowContext
# from rtg_main_package.service.rtg_service import RtgService


# class IsStop(py_trees.behaviour.Behaviour):
#     def __init__(self, name):
#         super().__init__(name=name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="stop_flag", access=py_trees.common.Access.READ
#         )
#         self.blackboard.register_key(
#             key="feedback_msg", access=py_trees.common.Access.WRITE
#         )
#         self.blackboard.register_key(
#             key="feedback_msg", access=py_trees.common.Access.READ
#         )

#     def update(self):
#         if self.blackboard.stop_flag:
#             self.blackboard.feedback_msg = "Stop flag is set to True"
#             return py_trees.common.Status.SUCCESS
#         return py_trees.common.Status.FAILURE


# class IsHavePlcInfo(py_trees.behaviour.Behaviour):
#     def __init__(self, name):
#         super().__init__(name=name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(key="plc_info", access=py_trees.common.Access.READ)
#         self.blackboard.register_key(
#             key="feedback_msg", access=py_trees.common.Access.WRITE
#         )

#     def update(self):
#         if self.blackboard.plc_info:
#             return py_trees.common.Status.SUCCESS
#         self.blackboard.feedback_msg = "Plc info is not available"
#         return py_trees.common.Status.FAILURE


# class FeedbackMsg(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str, state: RtgActionStatusEnum):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="feedback_msg", access=py_trees.common.Access.READ
#         )
#         self.state = state

#     def update(self) -> Status:
#         print(
#             f"Feedback message: {self.blackboard.feedback_msg}, state: {self.state}, move_step: {self.blackboard.move_step}"
#         )
#         return Status.SUCCESS


# class UpdateMoveStep(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str, move_step: RtgMoveStepEnum | None):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="move_step", access=py_trees.common.Access.WRITE
#         )
#         self.move_step = move_step

#     def update(self) -> Status:
#         self.blackboard.move_step = self.move_step
#         return Status.SUCCESS


# class RtgMove(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str, cb: Callable):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(key="action", access=py_trees.common.Access.WRITE)
#         self.blackboard.register_key(
#             key="target_pos", access=py_trees.common.Access.WRITE
#         )
#         self.cb = cb

#     def update(self) -> Status:
#         self.cb(self)
#         return Status.SUCCESS


# class GetTargetPos(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str, cb: Callable):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="target_pos", access=py_trees.common.Access.WRITE
#         )
#         self.cb = cb

#     def update(self) -> Status:
#         self.blackboard.target_pos = self.cb()
#         return Status.SUCCESS


# class IsSkipLiftHoist(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(key="plc_info", access=py_trees.common.Access.READ)
#         self.blackboard.register_key(
#             key="target_pos", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if self.blackboard.plc_info.hoist_height < self.blackboard.target_pos:
#             return Status.SUCCESS
#         return Status.FAILURE


# class IsSkipGantryMove(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(key="plc_info", access=py_trees.common.Access.READ)
#         self.blackboard.register_key(
#             key="target_pos", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if abs(self.blackboard.plc_info.gantry_pos - self.blackboard.target_pos) <= 0.1:
#             return Status.SUCCESS
#         return Status.FAILURE


# class IsSkipTrolleyMove(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(key="plc_info", access=py_trees.common.Access.READ)
#         self.blackboard.register_key(
#             key="target_pos", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if (
#             abs(self.blackboard.plc_info.trolley_pos - self.blackboard.target_pos)
#             <= 0.05
#         ):
#             return Status.SUCCESS
#         return Status.FAILURE


# class IsSkipHoistLower(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(key="plc_info", access=py_trees.common.Access.READ)
#         self.blackboard.register_key(
#             key="target_pos", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if (
#             abs(self.blackboard.plc_info.hoist_height - self.blackboard.target_pos)
#             <= 0.05
#         ):
#             return Status.SUCCESS
#         return Status.FAILURE


# class IsPick(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="action_type", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if self.blackboard.action_type == ActionTypeEnum.PICK:
#             return Status.SUCCESS
#         return Status.FAILURE


# class IsLand(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="action_type", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if self.blackboard.action_type == ActionTypeEnum.LAND:
#             return Status.SUCCESS
#         return Status.FAILURE


# class RequireConfirm(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="MC_confirm", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if self.blackboard.MC_confirm:
#             return Status.SUCCESS
#         return Status.RUNNING


# class Pick(Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)

#     def update(self) -> Status:
#         return Status.SUCCESS


# class Land(Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)

#     def update(self) -> Status:
#         return Status.SUCCESS
    
# class IsNotPark(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="action_type", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if self.blackboard.action_type != ActionTypeEnum.PARK:
#             return Status.SUCCESS
#         return Status.FAILURE
    
# class IsSupervise(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="action_mode", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if self.blackboard.action_mode == ActionModeEnum.SUPERVISE:
#             return Status.SUCCESS
#         return Status.FAILURE
    
# class IsSemiAuto(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="action_mode", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if self.blackboard.action_mode == ActionModeEnum.SEMI_AUTO:
#             return Status.SUCCESS
#         return Status.FAILURE
    
# class RequireSwitchActionMode(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)

#     def update(self) -> Status:
#         return Status.SUCCESS
    
# class SetSkipRemaining(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="skip_remaining", access=py_trees.common.Access.WRITE
#         )

#     def update(self) -> Status:
#         self.blackboard.skip_remaining = True
#         return Status.SUCCESS

# class IsSkipRemaining(py_trees.behaviour.Behaviour):
#     def __init__(self, name: str):
#         super().__init__(name)
#         self.blackboard = self.attach_blackboard_client(name="Rtg_Context")
#         self.blackboard.register_key(
#             key="skip_remaining", access=py_trees.common.Access.READ
#         )

#     def update(self) -> Status:
#         if self.blackboard.skip_remaining:
#             return Status.SUCCESS
#         return Status.FAILURE


# rtg_service = RtgService(context=RtgWorkFlowContext())


# def build_rtg_bt() -> py_trees.trees.BehaviourTree:

#     # Create a simple behavior tree
#     root = Selector("Root", True)
#     main_seq = Sequence("DoMainFlow", True)
#     failed_feedback = FeedbackMsg("FailedFeedback", RtgActionStatusEnum.ABORT)
#     is_have_plc_info_condition = IsHavePlcInfo("IsHavePlcInfo")

#     hoist_lift = Sequence("HoistLift", True)
#     update_movestep_to_hoistlifting = UpdateMoveStep(
#         "UpdateMoveStepToHoistLifting", RtgMoveStepEnum.HOIST_LIFTING
#     )
#     is_skip_lift_hoist = IsSkipLiftHoist("IsSkipLiftHoist")
#     hl_before_feedback = FeedbackMsg(
#         "FeedbackBeforeHoistLift", RtgActionStatusEnum.RUNNING
#     )
#     get_hoist_lift_target_pos = GetTargetPos("GetHoistLiftTargetPos", lambda: 0)
#     hoist_lift_action = RtgMove("HoistLiftAction", rtg_service.move_hoist)
#     update_movestep_to_hoistArrived = UpdateMoveStep(
#         "UpdateMoveStepToHoistArrived", RtgMoveStepEnum.HOIST_ARRIVE
#     )
#     hl_after_feedback = FeedbackMsg(
#         "FeedbackAfterHoistLift", RtgActionStatusEnum.RUNNING
#     )

#     do_hoist_lift = Selector("DoHoistLift", True)
#     do_hoist_lift.add_children(
#         [
#             is_skip_lift_hoist,
#             Sequence(
#                 "do_hoist_lift_seq",
#                 True,
#                 [
#                     hl_before_feedback,
#                     hoist_lift_action,
#                     update_movestep_to_hoistArrived,
#                     hl_after_feedback,
#                 ],
#             ),
#         ]
#     )
#     hoist_lift.add_children(
#         [
#             update_movestep_to_hoistlifting,
#             IsStop("IsStop"),
#             get_hoist_lift_target_pos,
#             do_hoist_lift,
#         ]
#     )

#     adjust_spreader = Sequence(
#         "AdjustSpreader",
#         True,
#         [
#             IsStop("IsStop"),
#             UpdateMoveStep("UpdateMoveStepToAdjustSpreader", None),
#         ],
#     )

#     do_move_gantry = Selector(
#         "DoMoveGantry",
#         True,
#         [
#             IsSkipGantryMove("IsSkipGantryMove"),
#             Sequence(
#                 "do_move_gantry_seq",
#                 True,
#                 [
#                     UpdateMoveStep(
#                         "UpdateMoveStepToWaitingConfirm",
#                         RtgMoveStepEnum.WAITING_CONFIRM,
#                     ),
#                     FeedbackMsg(
#                         "FeedbackBeforeMoveGantry", RtgActionStatusEnum.RUNNING
#                     ),
#                     RequireConfirm("RequireGantryMoveConfirm"),
#                     RtgMove("MoveGantryAction", rtg_service.move_gantry),
#                     UpdateMoveStep(
#                         "UpdateMoveStepToGantryArrived", RtgMoveStepEnum.GANTRY_ARRIVE
#                     ),
#                     FeedbackMsg("FeedbackAfterMoveGantry", RtgActionStatusEnum.RUNNING),
#                 ],
#             ),
#         ],
#     )

#     move_gantry = Sequence(
#         "MoveGantry",
#         True,
#         [
#             UpdateMoveStep("UpdateMoveStepToMoveGantry", RtgMoveStepEnum.GANTRY_MOVING),
#             IsStop("IsStop"),
#             GetTargetPos("GetGantryMoveTargetPos", lambda: 0),
#             do_move_gantry,
#         ],
#     )

#     do_move_trolley = Selector(
#         "DoMoveTrolley",
#         True,
#         [
#             IsSkipTrolleyMove("IsSkipTrolleyMove"),
#             Sequence(
#                 "do_move_trolley_seq",
#                 True,
#                 [
#                     FeedbackMsg(
#                         "FeedbackBeforeMoveTrolley", RtgActionStatusEnum.RUNNING
#                     ),
#                     RtgMove("MoveTrolleyAction", rtg_service.move_trolley),
#                     UpdateMoveStep(
#                         "UpdateMoveStepToTrolleyArrived", RtgMoveStepEnum.TROLLEY_ARRIVE
#                     ),
#                     FeedbackMsg(
#                         "FeedbackAfterMoveTrolley", RtgActionStatusEnum.RUNNING
#                     ),
#                 ],
#             ),
#         ],
#     )

#     move_trolley = Sequence(
#         "MoveTrolley",
#         True,
#         [
#             UpdateMoveStep(
#                 "UpdateMoveStepToMoveTrolley", RtgMoveStepEnum.TROLLEY_MOVING
#             ),
#             IsStop("IsStop"),
#             GetTargetPos("GetTrolleyMoveTargetPos", lambda: 0),
#             do_move_trolley,
#         ],
#     )

#     which_action_mode = Selector("WhichActionMode", True, [
#             Sequence("IsSupervise", True,[
#                 IsSupervise("IsSupervise"),
#                 RequireConfirm("RequireConfirm"),
#             ]),
#             Sequence("IsSemiAuto",True,[
#                 IsSemiAuto("IsSemiAuto"),
#                 RequireSwitchActionMode("RequireSwitchAction"),
#                 SetSkipRemaining("SetSkipRemaining"),
#             ])
#     ])

#     which_action_type = Selector("WhichActionType", True, [
#         Sequence("do_not_park",True,[
#             IsNotPark("IsNotPark"),
#             which_action_mode,
#         ]),
#         Success("return node success")
#     ])

#     do_hoist_lower = Selector(
#         "DoHoistLower",
#         True,
#         [
#             IsSkipHoistLower("IsSkipHoistLower"),
#             Sequence(
#                 "do_hoist_lower_seq",
#                 True,
#                 [
#                     FeedbackMsg(
#                         "FeedbackBeforeLowerHoist", RtgActionStatusEnum.RUNNING
#                     ),
#                     which_action_type,
#                     Selector("LowerHoistAction_sel", True, [
#                         IsSkipRemaining("IsSkipRemaining"),
#                         RtgMove("LowerHoistAction", rtg_service.move_hoist),
#                         UpdateMoveStep(
#                             "UpdateMoveStepToHoistArrived", RtgMoveStepEnum.HOIST_ARRIVE
#                         ),
#                         FeedbackMsg("FeedbackAfterLowerHoist", RtgActionStatusEnum.RUNNING),
#                     ])
#                 ],
#             ),
#         ],
#     )

#     hoist_lower = Sequence(
#         "HoistLower",
#         True,
#         [
#             UpdateMoveStep(
#                 "UpdateMoveStepToHoistLower", RtgMoveStepEnum.HOIST_LOWERING
#             ),
#             IsStop("IsStop"),
#             GetTargetPos("GetHoistLowerTargetPos", lambda: 0),
#             do_hoist_lower,
#         ],
#     )

#     pick_or_land = Selector(
#         "PickOrLand",
#         True,
#         [
#             Sequence(
#                 "do_pick_seq",
#                 True,
#                 [
#                     IsPick("IsPick"),
#                     UpdateMoveStep("UpdateMoveStepToPicking", RtgMoveStepEnum.PICKING),
#                     IsStop("IsStop"),
#                     FeedbackMsg("FeedbackBeforePick", RtgActionStatusEnum.RUNNING),
#                     Pick("PickAction"),
#                     UpdateMoveStep(
#                         "UpdateMoveStepToPickCompleted", RtgMoveStepEnum.PICK_COMPLETE
#                     ),
#                     FeedbackMsg("FeedbackAfterPick", RtgActionStatusEnum.RUNNING),
#                 ],
#             ),
#             Sequence(
#                 "do_land_seq",
#                 True,
#                 [
#                     IsLand("IsLand"),
#                     UpdateMoveStep("UpdateMoveStepToLanding", RtgMoveStepEnum.LANDING),
#                     IsStop("IsStop"),
#                     FeedbackMsg("FeedbackBeforeLand", RtgActionStatusEnum.RUNNING),
#                     Land("LandAction"),
#                     UpdateMoveStep(
#                         "UpdateMoveStepToDropCompleted", RtgMoveStepEnum.DROP_COMPLETE
#                     ),
#                     FeedbackMsg("FeedbackAfterLand", RtgActionStatusEnum.RUNNING),
#                 ],
#             ),
#         ],
#     )

#     move_to_stop_pos = Sequence(
#         "MoveToStopPos",
#         True,
#         [
#             UpdateMoveStep(
#                 "UpdateMoveStepToHoistLifting", RtgMoveStepEnum.HOIST_LIFTING
#             ),
#             IsStop("IsStop"),
#             FeedbackMsg("FeedbackBeforeLiftHoist", RtgActionStatusEnum.RUNNING),
#             GetTargetPos("GetHoistLiftTargetPos", lambda: 0),
#             RtgMove("LiftHoistAction", rtg_service.move_hoist),
#             UpdateMoveStep(
#                 "UpdateMoveStepToHoistArrived", RtgMoveStepEnum.HOIST_ARRIVE
#             ),
#             FeedbackMsg("FeedbackAfterLiftHoist", RtgActionStatusEnum.RUNNING),
#         ],
#     )

#     main_seq.add_children(
#         [
#             is_have_plc_info_condition,
#             hoist_lift,
#             adjust_spreader,
#             move_gantry,
#             move_trolley,
#             hoist_lower,
#             Selector("pick_or_land_sel",True,[
#                 IsSkipRemaining("IsSkipRemaining"),
#                 pick_or_land
#             ]),
#             Selector("do_not_park_sel",True,[
#                 IsSkipRemaining("IsSkipRemaining"),
#                 move_to_stop_pos
#             ]),
#             FeedbackMsg("FeedbackActionCompleted", RtgActionStatusEnum.COMPLETE),
#         ]
#     )
#     root.add_children([main_seq, failed_feedback])

#     # Create a behavior tree runner
#     return py_trees.trees.BehaviourTree(root)


# def test_bt():
#     behavior_tree = build_rtg_bt()
#     py_trees.display.render_dot_tree(behavior_tree.root, name="my_behavior_tree")

#     # # Tick the behavior tree
#     # while behavior_tree.root.status != py_trees.common.Status.SUCCESS and behavior_tree.root.status != py_trees.common.Status.FAILURE:
#     #     # Print the status of the root node
#     #     print(f"Root status: {behavior_tree.root.status}")
#     #     # Tick the behavior tree
#     #     behavior_tree.tick()

#     # print("Behavior tree finished execution.")
