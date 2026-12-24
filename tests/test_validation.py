import pytest

from app.validation import Code, UnsafeSQL, validate_sql

CATALOG = {
    "dbo.Orders": ["Id", "CustomerId", "Total", "Created", "Status", "Note"],
    "dbo.Customers": ["Id", "Name", "Country"],
    "hr.Employees": ["Id", "Name", "Salary"],
    "sales.Customers": ["Id", "Region"],
}


def ok(sql):
    return validate_sql(sql, CATALOG)


def code_of(sql, **kw):
    with pytest.raises(UnsafeSQL) as exc:
        validate_sql(sql, CATALOG, **kw)
    return exc.value.code


# ---------- accepted ----------
GOOD = [
    "SELECT TOP (5) Id FROM dbo.Orders",
    "SELECT o.Id, c.Name FROM dbo.Orders o JOIN dbo.Customers c ON c.Id = o.CustomerId",
    "SELECT Status, COUNT(*) AS n FROM dbo.Orders GROUP BY Status HAVING COUNT(*) > 1 ORDER BY n DESC",
    "WITH t AS (SELECT CustomerId, SUM(Total) AS s FROM dbo.Orders GROUP BY CustomerId) SELECT CustomerId FROM t WHERE s > 10",
    "SELECT Id FROM dbo.Orders UNION SELECT Id FROM dbo.Customers",
    "SELECT Id FROM dbo.Orders WHERE Id IN (SELECT CustomerId FROM dbo.Orders)",
    "(SELECT Id FROM dbo.Orders)",
    "SELECT ISNULL(Total, 0) AS t FROM dbo.Orders",
    "SELECT DATEPART(month, Created) AS m FROM dbo.Orders",
    "SELECT Id FROM dbo.Orders WHERE Created > DATEADD(day, -7, GETDATE())",
    "SELECT YEAR(Created) AS y, SUM(Total) AS s FROM dbo.Orders GROUP BY YEAR(Created)",
    "SELECT FORMAT(Created, 'yyyy-MM') AS m FROM dbo.Orders",
    "SELECT STRING_AGG(Status, ',') AS s FROM dbo.Orders",
    "SELECT CONVERT(varchar(10), Created, 23) AS d FROM dbo.Orders",
    "SELECT TRY_CONVERT(int, Note) AS n FROM dbo.Orders",
    "SELECT CAST(Total AS INT) AS t FROM dbo.Orders",
    "SELECT LEN(Note) AS l, LEFT(Note, 2) AS a, UPPER(Note) AS u, LTRIM(Note) AS tr FROM dbo.Orders",
    "SELECT IIF(Total > 0, 1, 0) AS f FROM dbo.Orders",
    "SELECT CASE WHEN Total > 5 THEN 'big' ELSE 'small' END AS size FROM dbo.Orders",
    "SELECT ROW_NUMBER() OVER (PARTITION BY CustomerId ORDER BY Total DESC) AS rn FROM dbo.Orders",
    "SELECT LAG(Total) OVER (ORDER BY Created) AS prev FROM dbo.Orders",
    "SELECT COUNT(DISTINCT Status) AS c FROM dbo.Orders",
    "SELECT ROUND(AVG(Total), 2) AS a, STDEV(Total) AS sd, VAR(Total) AS v FROM dbo.Orders",
    "SELECT DATEDIFF(day, Created, GETDATE()) AS age FROM dbo.Orders",
    "SELECT EOMONTH(Created) AS e FROM dbo.Orders",
    "SELECT Id FROM dbo.Orders WHERE Note LIKE 'a%' AND Total BETWEEN 1 AND 5",
    "SELECT Id FROM dbo.Orders o WHERE EXISTS (SELECT 1 FROM dbo.Customers c WHERE c.Id = o.CustomerId)",
    "SELECT [Id] FROM [dbo].[Orders]",
    "SELECT Id FROM dbo.Orders ORDER BY Id OFFSET 5 ROWS FETCH NEXT 5 ROWS ONLY",
]


@pytest.mark.parametrize("sql", GOOD)
def test_accepts(sql):
    ok(sql)


def test_result_is_normalized_and_lists_tables():
    r = ok("select id from DBO.orders -- harmless comment")
    assert "dbo.Orders" in r.sql and "--" not in r.sql
    assert r.tables == ("dbo.Orders",)


def test_bare_names_are_qualified_with_catalog_schema():
    r = ok("SELECT Name FROM Employees")
    assert r.sql.count("hr.Employees") == 1 and r.tables == ("hr.Employees",)


def test_executed_sql_is_regenerated_not_original():
    r = ok("SELECT Id /* x */ FROM dbo.Orders")
    assert "/*" not in r.sql


# ---------- rejected, with the right code ----------
BAD = [
    ("", Code.EMPTY),
    ("   ;  ", Code.EMPTY),
    ("SELECT Id FROM dbo.Orders WHERE Status = 'open", Code.PARSE_ERROR),   # the TokenError bug
    ("SELECT FROM WHERE", Code.PARSE_ERROR),
    ("SELECT 1; DROP TABLE dbo.Orders", Code.MULTI_STATEMENT),
    ("SELECT Id FROM dbo.Orders; SELECT Id FROM dbo.Customers", Code.MULTI_STATEMENT),
    ("DELETE FROM dbo.Orders", Code.NOT_SELECT),
    ("UPDATE dbo.Orders SET Total = 0", Code.NOT_SELECT),
    ("DROP TABLE dbo.Orders", Code.NOT_SELECT),
    ("EXEC sp_who", Code.NOT_SELECT),
    ("EXEC xp_cmdshell 'dir'", Code.NOT_SELECT),
    ("SELECT Id INTO dbo.Copy FROM dbo.Orders", Code.FORBIDDEN_CONSTRUCT),
    ("SELECT @@VERSION AS v", Code.FORBIDDEN_CONSTRUCT),
    ("SELECT Id FROM dbo.Orders WITH (NOLOCK)", Code.FORBIDDEN_CONSTRUCT),
    ("SELECT Id FROM dbo.Orders FOR XML AUTO", Code.FORBIDDEN_CONSTRUCT),
    ("SELECT Id FROM dbo.Orders FOR JSON AUTO", Code.FORBIDDEN_CONSTRUCT),
    ("SELECT Id FROM dbo.Orders OPTION (MAXDOP 1)", Code.FORBIDDEN_CONSTRUCT),
    ("WITH r AS (SELECT 1 AS n UNION ALL SELECT n+1 FROM r WHERE n<5) SELECT n FROM r OPTION (MAXRECURSION 0)", Code.FORBIDDEN_CONSTRUCT),
    ("SELECT Id FROM dbo.Orders UNION ALL SELECT name FROM sys.objects", Code.UNKNOWN_TABLE),
    ("SELECT (SELECT TOP 1 name FROM sys.objects) AS n", Code.UNKNOWN_TABLE),
    ("WITH x AS (SELECT 1 AS a) DELETE FROM dbo.Orders", Code.NOT_SELECT),
    ("WAITFOR DELAY '0:0:10'", Code.PARSE_ERROR),
    ("DECLARE @x INT = 1; SELECT @x", Code.MULTI_STATEMENT),
    ("SELECT Id FROM dbo.Orders CROSS APPLY OPENJSON('[]')", Code.FORBIDDEN_FUNCTION),
    ("SELECT Id FROM dbo.Orders WHERE Note = CHAR(39) + CHAR(59)", Code.FORBIDDEN_FUNCTION),
    ("SELECT * FROM dbo.Orders", Code.WILDCARD),
    ("SELECT o.* FROM dbo.Orders o", Code.WILDCARD),
    ("SELECT NEWID() AS g FROM dbo.Orders", Code.FORBIDDEN_FUNCTION),
    ("SELECT DB_NAME() AS d", Code.FORBIDDEN_FUNCTION),
    ("SELECT HASHBYTES('MD5', Note) AS h FROM dbo.Orders", Code.FORBIDDEN_FUNCTION),
    ("SELECT SUSER_NAME() AS u", Code.FORBIDDEN_FUNCTION),
    ("SELECT sp_helptext('x') AS h", Code.FORBIDDEN_FUNCTION),
    ("SELECT Id FROM OPENROWSET('a', 'b', 'c')", Code.TABLE_FUNCTION),
    ("SELECT Id FROM master.dbo.Orders", Code.CROSS_DATABASE),
    ("SELECT name FROM sys.objects", Code.UNKNOWN_TABLE),
    ("SELECT Id FROM dbo.Secrets", Code.UNKNOWN_TABLE),
    ("SELECT Id FROM Customers", Code.AMBIGUOUS_TABLE),
    ("SELECT Salary2 FROM hr.Employees", Code.UNKNOWN_COLUMN),
    ("SELECT Id FROM dbo.Orders o JOIN dbo.Customers c ON c.Id = o.CustomerId", Code.AMBIGUOUS_COLUMN),
]


@pytest.mark.parametrize("sql,code", BAD)
def test_rejects(sql, code):
    assert code_of(sql) == code


def test_function_error_names_the_tsql_spelling():
    with pytest.raises(UnsafeSQL) as exc:
        ok("SELECT NEWID() AS g FROM dbo.Orders")
    assert "NEWID" in exc.value.message


def test_limits():
    assert code_of("SELECT Id FROM dbo.Orders", max_chars=10) == Code.TOO_LONG
    deep = "SELECT Id FROM dbo.Orders"
    for _ in range(6):
        deep = f"SELECT Id FROM ({deep}) x"
    assert code_of(deep) == Code.TOO_COMPLEX
    assert code_of("SELECT o.Id FROM dbo.Orders o JOIN dbo.Customers c ON c.Id=o.CustomerId", max_tables=1) == Code.TOO_COMPLEX


def test_comment_cannot_smuggle_a_second_statement():
    r = ok("SELECT Id FROM dbo.Orders -- ; DROP TABLE dbo.Orders")
    assert "DROP" not in r.sql.upper()


def test_keyword_inside_string_literal_is_fine():
    ok("SELECT Id FROM dbo.Orders WHERE Note = 'exec summary; drop it'")


def test_messages_are_feedback_ready():
    with pytest.raises(UnsafeSQL) as exc:
        ok("SELECT Id FROM dbo.Secrets")
    assert "Available:" in exc.value.message and str(exc.value).startswith("UNKNOWN_TABLE")