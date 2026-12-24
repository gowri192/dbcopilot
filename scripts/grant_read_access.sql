-- 1. A user with no login: nobody can connect as it, it can only be impersonated.
CREATE USER copilot_reader WITHOUT LOGIN;

-- 2. What it may do: read data and see table definitions.
GRANT SELECT TO copilot_reader;
GRANT VIEW DEFINITION TO copilot_reader;

-- 3. Explicit denies. A DENY beats any GRANT, even one added later through a role.
DENY INSERT, UPDATE, DELETE, EXECUTE, ALTER TO copilot_reader;
DENY CREATE TABLE, CREATE VIEW, CREATE PROCEDURE, CREATE FUNCTION TO copilot_reader;

-- 4. Let the application impersonate it.
GRANT IMPERSONATE ON USER::copilot_reader TO [app_user];