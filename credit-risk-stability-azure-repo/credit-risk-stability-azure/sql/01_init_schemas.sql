-- Phase 1: Initialize layered warehouse schemas in Azure SQL Database
IF NOT EXISTS (SELECT * FROM sys.schemas WHERE name = 'stg')  EXEC('CREATE SCHEMA stg');
IF NOT EXISTS (SELECT * FROM sys.schemas WHERE name = 'feat') EXEC('CREATE SCHEMA feat');
IF NOT EXISTS (SELECT * FROM sys.schemas WHERE name = 'mart') EXEC('CREATE SCHEMA mart');
GO

SELECT name AS schema_name
FROM sys.schemas
WHERE name IN ('stg', 'feat', 'mart');
