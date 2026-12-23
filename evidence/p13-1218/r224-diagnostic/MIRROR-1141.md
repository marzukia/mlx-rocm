# hall-monitor #1141 repair record

STATUS=REPAIR_VERIFIED; SCOPED_CHDIR_COUNT=16; CORE_SHARED_REPOSITORY=group; NON_GROUP_WRITABLE_OBJECT_DIRS=0.
The permission change added group write only to the 16 affected object directories and set core.sharedRepository=group. No refs were rewritten during the permission change and no control was bypassed.
VERIFICATION_PUSH=candidate/r116-retile fast-forwarded from 14a9f045533414516949809ebca30c7e577138c6 to 82301980d8963d98dbe440dbf6171d2e3cba4726. Mirror and GitHub match. candidate/r224-diagnostic remains a8c401ed3329f210fb55e427fe93a35f598560e1 on both remotes.
ISSUE_COMMENT=https://github.com/marzukia/hall-monitor/issues/1141#issuecomment-7978427518
