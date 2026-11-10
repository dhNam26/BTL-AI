#  Contributing Guidelines (For contributors)

Thank you for contributing to this project! To maintain code quality and ensure smooth collaboration, all team members are expected to follow the guidelines below.

##  1. Branch Management

- Always create a **separate branch** when developing new features, fixing bugs, or modifying existing code.
- Do not push changes directly to the `main` branch.
- Keep each branch focused on a specific feature, bug fix, or task.

**Recommended branch naming conventions:**

| Type | Branch Name Example |
|---|---|
| Feature | `feature/user-authentication` |
| Bug Fix | `fix/login-error` |
| Refactor | `refactor/game-logic` |
| Documentation | `docs/update-readme` |

## 🔀 2. Pull Request Workflow

Follow these steps when contributing:

1. Create a new branch for your task.
2. Implement and test your changes.
3. Commit and push your changes to your branch.
4. Create a **Pull Request (PR)** only after your work is complete.
5. Notify other team members via **Zalo** after creating the PR.
6. Wait for team members to review your code before merging.

> [!IMPORTANT]
> Every Pull Request must be reviewed before being merged into `main`.

### Pull Request Description

Each PR must clearly explain:

- **What changed:** A summary of the code modifications.
- **Why:** The purpose of the changes.
- **Testing:** How the changes were tested (if applicable).

**Example:**

```md
## Description
Implemented user authentication functionality.

## Changes
- Added login and registration forms.
- Implemented authentication validation.
- Improved error handling.

## Testing
- Verified successful login and registration.
- Tested invalid credentials.
```

## 📝 3. Commit Message Convention

All commit messages **MUST follow the Conventional Commits standard** and be written **100% in English**.

### Commit Format

```text
<type>: <description>
```

### Allowed Commit Types

| Type | Description |
|---|---|
| `feat` | Introduce a new feature |
| `fix` | Fix a bug |
| `docs` | Update documentation |
| `style` | Formatting changes without affecting logic |
| `refactor` | Restructure code without changing functionality |
| `test` | Add or update tests |
| `chore` | Maintenance tasks |
| `perf` | Improve performance |
| `build` | Changes to the build system or dependencies |
| `ci` | Changes to CI/CD configuration |

### Good Commit Examples ✅

```bash
git commit -m "feat: add user authentication"
git commit -m "fix: resolve login validation error"
git commit -m "refactor: optimize minimax algorithm"
git commit -m "docs: update installation guide"
```

### Bad Commit Examples ❌

```bash
git commit -m "update"
git commit -m "fix bug"
git commit -m "sua loi dang nhap"
git commit -m "done"
```

> [!WARNING]
> Commit messages that do not follow the required format or contain Vietnamese will not be accepted.

## ✅ 4. Pre-PR Checklist

Before creating a Pull Request, make sure:

- [ ] All changes are committed to a separate branch.
- [ ] The implementation is complete.
- [ ] The code has been tested.
- [ ] All commit messages follow Conventional Commits.
- [ ] All commit messages are written in English.
- [ ] The PR description clearly explains the changes.
- [ ] Team members have been notified via Zalo after the PR is created.

---

**Thank you for helping keep our codebase clean, organized, and maintainable! 🚀**
