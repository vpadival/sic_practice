# Installation of Blender MCP Using Claude AI

## Aim

To install and configure Blender MCP using Claude AI for creating and manipulating 3D models through natural language commands.

## Overview

This guide uses **Method A – Automatic Installation** of the official MCP for Blender setup. It is simpler than the manual method because it removes the need to:

- manually download `addon.py`
- install the add-on by hand
- edit Claude's JSON configuration file

The setup utility installs and enables the Blender add-on and configures Claude Desktop automatically.

## Prerequisites

Before running the automatic setup, install:

- Blender
- Claude Desktop
- uv (Python package manager)

The steps below cover each of these.

## Procedure

### Step 1: Install Blender

Download and install Blender from <https://www.blender.org/download/>.

### Step 2: Install Claude Desktop

Download and install Claude Desktop from <https://claude.ai/download/> and sign in to your account.

### Step 3: Install the UV Package Manager

Open Windows PowerShell and run:

```powershell
winget install --id=astral-sh.uv -e
```

Restart PowerShell and verify the installation:

```powershell
uv --version
```

### Step 4: Install Blender MCP

Close Blender and Claude Desktop completely, then run the following in PowerShell:

```powershell
uvx mcp-for-blender setup
```

Select **Claude Desktop** when prompted. The setup utility automatically installs the Blender MCP add-on and configures Claude Desktop.

### Step 5: Start the MCP Server

1. Reopen Blender and Claude Desktop.
2. Press `N` in the Blender 3D viewport.
3. Select the **MCP for Blender** tab.
4. Click **Start MCP Server** if it is not already running.

### Step 6: Verify the Connection

Open Claude Desktop and enter this prompt:

```
Get the current Blender scene information.
```

### Step 7: Generate a 3D Model

Enter a suitable prompt in Claude Desktop, for example:

```
Create a blue sphere next to the default cube in Blender.
```

Allow tool execution when prompted and observe the generated 3D object in Blender.

## Result

Blender MCP is successfully integrated with Claude AI upon verification, enabling the creation and manipulation of 3D objects using natural language commands.

## Troubleshooting

Manual add-on installation and JSON configuration are only necessary if the automatic installation fails.
