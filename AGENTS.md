# 课程项目规则

## 临时文件

- 本规则适用于整个课程项目。处理某一讲的作业时，把临时脚本、校对副本、排版预览等放在该讲的 `作业/.tmp/<任务名>/` 下。跨讲次或项目根目录的任务使用项目根目录下的 `.tmp/<任务名>/`。
- 运行脚本或调用 WPS 等工具前，先建好本次任务的临时目录。将可配置的临时路径（包括当前进程的 `TEMP`、`TMP` 和 `TMPDIR`）指向该目录，避免将任务文件写入 C 盘的系统临时目录。
- 核对完交付文件后，只清理本次任务创建的临时目录。用户要求保留的代码、图表和中间结果直接存入指定的作业目录，供后续查阅。

## 推送到 GitHub

本项目统一通过 SSH 推送到 GitHub。首次配置本地仓库时，运行 `git remote set-url --push origin git@github.com:Ziqiang-Liu/health-big-data-course.git` 设置推送地址。之后用 `git push origin <分支名>` 推送，例如 `git push origin main`。
