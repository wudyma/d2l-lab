# 发布与代码运行

这套课件可以直接部署到 Netlify 等静态网站。点击“运行”时，Python 在学生浏览器的 Web Worker 中通过 Pyodide / WebAssembly 执行。Netlify 提供课件、解释器和资料文件；当前实现不把编辑器代码提交给服务器执行。

```mermaid
flowchart LR
  N[Netlify 静态文件] --> P[学生浏览器：课件与代码编辑器]
  N --> W[Web Worker：Pyodide / Python]
  P -->|点击运行，传入代码| W
  W -->|返回输出或错误| P
```

## Netlify 设置

本仓库已配置 `netlify.toml`，使用以下设置：

| 设置 | 值 |
| --- | --- |
| Base directory | 仓库根目录，留空 |
| Build command | `bun run build` |
| Publish directory | `dist` |
| 课程地址 | `https://你的域名/deep-learning-ai/` |
| 资料下载 | `https://你的域名/deep-learning-ai/materials/` |

使用仓库现有 Bun workspace 和锁文件安装依赖。D2L 的 `build` 会先执行 `prepare-assets`，将锁定版本的 Pyodide 核心文件复制到 `public/runtime/pyodide-v0.27.7/`，再一起输出到 `dist/deep-learning-ai/`。资料复制采用目录与扩展名白名单，不包含 `exam/`。生成文件无需提交 Git。

仅调试本课程时可以运行 `bun run --cwd teachings/deep-learning-ai build`。手动上传 D2L 独立站点使用下面的专用打包命令；仅上传源 Markdown 不够。

`/deep-learning-ai/*` 的 200 rewrite 支持刷新任意幻灯片地址；已有静态文件优先，因此运行时和 Notebook 会直接返回。运行时版本目录采用长期缓存，Worker 脚本要求重新验证，WASM 设置 `application/wasm`。更换 Pyodide 版本时要同步修改依赖、准备脚本、Worker 路径及缓存规则。

旧 `/d2l` 与 `/d2l/*` 使用 301 跳转至新路径，并保留页码及资料路径。全站 `netlify.toml` 与独立部署包 `_redirects` 均包含兼容规则；教材 `zh.d2l.ai` 链接、`d2l-lab` 学生项目模板名称与内部样式标识保持原义。

## 手动上传 D2L 独立站点

在仓库根目录执行：

```bash
bun run --cwd teachings/deep-learning-ai package:netlify
```

生成 `teachings/deep-learning-ai/.work/deep-learning-ai-netlify.zip` 和可直接上传的 `.work/netlify-site/` 文件夹。脚本先重新准备资料与 Python 运行时，再在全新的目录构建课件，避免带入旧版本的哈希资源。包内保留 `/deep-learning-ai/` 路径，域名首页自动进入课件。

解压 ZIP 后，将包含 `index.html`、`_redirects`、`_headers` 和 `deep-learning-ai/` 的整个目录拖入 [Netlify Drop](https://app.netlify.com/drop)。更新已有 D2L 独立站点时，使用该项目的 Production deploys 上传区。文件已经构建完成，不需要设置构建命令或 Python 服务；[官方拖拽部署步骤](https://docs.netlify.com/start/quickstarts/netlify-drop-quickstart/)可供核对。

手动部署的路由和响应头由包根目录 `_redirects`、`_headers` 提供，不依赖仓库外部的 `netlify.toml`。本包仅含 D2L，供独立课程站点使用；已有多课程站点需另行打包全站。脚本只在本地打包，不登录或发布到 Netlify。

## 学生需要什么

- **28 个轻量实验**：现代浏览器即可。首次下载运行时核心文件约 13.2 MiB（传输压缩前），后续可利用浏览器缓存；不依赖外部 Python CDN。首次打开仍需要网络，并未实现完整离线缓存。
- **7 个机制可视化**：浏览器直接交互，不需要 Python 环境。
- **12 个 PyTorch Notebook（11 个实践实验 + 1 个机制核对）**：下载 Notebook，在本地 Jupyter 或学校提供的计算环境运行。浏览器实验没有预装 `torch`，不能把完整训练代码直接粘贴进去运行。安装步骤见 [README](README.md#本地讲义与训练)。

真实数据案例可从资料页同时下载 Notebook 和数据；把文件放在同一目录，到 CPU 环境执行。课程包包含四个外部开放数据文件，约 4.7 MiB。

同一实验页复用解释器，但每次使用新的变量作用域；导入的模块和文件系统并非每次彻底重建。停止、重置或离开页面会终止 Worker。加载超过 90 秒、单次执行超过 15 秒或输出超过 20,000 字符会报告错误或停止。长训练请使用 Notebook。

当前浏览器示例只用 Python 标准库。新增 NumPy 等第三方库需要把相应 Pyodide 包也准备到站点并明确加载，不能直接假设 `pip install` 或任意原生 Python 包可用。若以后接入真实大模型 API，应将密钥保存在后端环境变量中，由受限 API 代理请求；本课件目前没有这类 API 调用。

## 发布后检查

1. 打开 `/deep-learning-ai/`，运行第一章实验，结果应含 `37.0`；改成 `print(6 * 7)` 后应输出 `42`。
2. 在浏览器 Network 中确认运行时来自本站 `/deep-learning-ai/runtime/pyodide-v0.27.7/`，没有跳转为课件 HTML。WASM 响应类型应为 `application/wasm`。
3. 打开 `/deep-learning-ai/materials/`，下载一个 Notebook，确认得到 JSON 格式的 `.ipynb` 文件。
4. 直接访问并刷新 `/deep-learning-ai/10`，确认能回到相应幻灯片。

本地自动验证见 [验证记录](VALIDATION.md)。生产入口为 https://zheng-teachings.netlify.app/deep-learning-ai/；推送后应按上面四项检查实际 Netlify 响应。构建使用 `bun run build`，让 Slidev 按其 Node 入口运行；不要用 `--bun` 强制替换运行时。课程索引会在全部课件构建后写入 `dist/teachings-metadata.json`。

参考：[Pyodide 静态部署说明](https://pyodide.org/en/stable/usage/downloading-and-deploying.html)、[Netlify rewrites 与静态文件优先规则](https://docs.netlify.com/manage/routing/redirects/rewrites-proxies/)。
